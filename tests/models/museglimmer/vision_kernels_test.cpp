// tests/models/museglimmer/vision_kernels_test.cpp - the vision tower's position resampling and its video pool against host
// references, on non-square patch grids, without a pack: launch_embed reads the position table at the reference's
// coordinates (a window-order permutation of the rows, a gh != gw grid, and the transposed reading differs), and
// launch_post_pool_shuffle's LayerNorm, pool x pool average and 2 x 2 shuffle land each value in its place within one bf16
// step of a double reference. Exits 77 without a GPU.
#include "models/museglimmer/vision/kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

namespace {

using namespace basalt::models::museglimmer::vision;

int failures = 0;

void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++failures;
}

#define CU(x)                                                                                  \
    do {                                                                                       \
        if ((x) != cudaSuccess) {                                                              \
            std::printf("FAIL %s: %s\n", #x, cudaGetErrorString(cudaGetLastError()));          \
            std::exit(1);                                                                      \
        }                                                                                      \
    } while (0)

template <class T>
T* upload(const std::vector<T>& h) {
    T* d = nullptr;
    CU(cudaMalloc(&d, h.size() * sizeof(T)));
    CU(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
    return d;
}

template <class T>
std::vector<T> download(const T* d, size_t n) {
    std::vector<T> h(n);
    CU(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost));
    return h;
}

float bf16_to_float(uint16_t b) {
    const uint32_t u = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

float ref_e4m3(uint8_t c) {
    const float sgn = (c & 0x80u) ? -1.0f : 1.0f;
    const int exp = (c >> 3) & 0x0Fu;
    const int man = c & 0x07u;
    if (exp == 15 && man == 7) return std::nanf("");
    if (exp == 0) return sgn * std::ldexp((float) man, -9);
    return sgn * std::ldexp(1.0f + (float) man / 8.0f, exp - 7);
}

float ref_ue8m0(uint8_t u) {
    return u == 255u ? 0.0f : std::ldexp(1.0f, (int) u - 127);
}

uint16_t float_to_bf16_rn(float f) {
    if (std::isnan(f)) return 0x7FC0u;
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}

void mxfp8_bf16_case() {
    constexpr int rows = 5, K = 256;  // 10 blocks: non-multiple of kWarpsPerCta (8) exercises tail guard
    constexpr int blocks_per_row = K / 128;
    constexpr size_t n_blocks = (size_t) rows * blocks_per_row;
    const uint8_t sample_scales[8] = {0u, 1u, 118u, 120u, 127u, 130u, 135u, 255u};
    std::vector<uint8_t> packed(n_blocks * 132, 0);
    std::vector<uint16_t> want((size_t) rows * K, 0);
    for (size_t b = 0; b < n_blocks; ++b) {
        uint8_t* blk = packed.data() + b * 132;
        for (int g = 0; g < 4; ++g) blk[g] = sample_scales[(b * 4 + g) % 8];
        for (int i = 0; i < 128; ++i) {
            uint8_t code = (uint8_t) ((b * 128 + i) & 0xFFu);
            if ((code & 0x7Fu) == 0x7Fu) code = 0x7Eu;  // exclude NaN codes (forbidden by converter)
            blk[4 + i] = code;
            const float ref = ref_e4m3(code) * ref_ue8m0(blk[i >> 5]);
            want[b * 128 + i] = float_to_bf16_rn(ref);
        }
    }
    uint8_t* d_in = upload(packed);
    uint16_t* d_out = nullptr;
    CU(cudaMalloc(&d_out, want.size() * 2));
    CU(cudaMemset(d_out, 0xFF, want.size() * 2));
    launch_mxfp8_bf16(d_in, rows, K, d_out, nullptr);
    CU(cudaDeviceSynchronize());
    const std::vector<uint16_t> got = download(d_out, want.size());
    size_t mismatch = 0;
    for (size_t i = 0; i < want.size(); ++i) {
        if (got[i] != want[i]) ++mismatch;
    }
    char what[160];
    std::snprintf(what, sizeof what, "mxfp8_bf16: %d x %d (%zu blocks, all E4M3FN codes & UE8M0 edge scales): %zu mismatches",
                  rows, K, n_blocks, mismatch);
    check(mismatch == 0, what);
    cudaFree(d_in), cudaFree(d_out);
}

void nvfp4_bf16_case() {
    constexpr int rows = 256, K = 128, G = K / 16;
    constexpr float kE2m1[16] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f, -0.f, -.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};
    const size_t code_bytes = (size_t) rows * K / 2;
    const size_t scale_bytes = (size_t) rows * G;
    std::vector<uint8_t> planes(code_bytes + scale_bytes, 0);
    std::mt19937 rng(42);
    for (size_t j = 0; j < code_bytes; ++j) planes[j] = (uint8_t) (rng() & 0xFFu);
    for (size_t i = 0; i < scale_bytes; ++i) {
        uint8_t sc = (uint8_t) ((i * 37u) & 0xFFu);
        if ((sc & 0x7Fu) == 0x7Fu) sc = 0x7Eu;
        planes[code_bytes + i] = sc;
    }
    uint8_t* d_in = upload(planes);
    uint16_t* d_out = nullptr;
    CU(cudaMalloc(&d_out, (size_t) rows * K * 2));
    launch_nvfp4_bf16(d_in, rows, K, d_out, nullptr);
    CU(cudaDeviceSynchronize());
    const std::vector<uint16_t> got = download(d_out, (size_t) rows * K);
    size_t mismatch = 0;
    for (int r = 0; r < rows; ++r) {
        for (int k = 0; k < K; k += 2) {
            const int g = k / 16;
            const size_t at = (((size_t) (r / 128) * (G / 4) + g / 4) * 32 + r % 32) * 16 + ((r % 128) / 32) * 4 + g % 4;
            const float s = ref_e4m3(planes[code_bytes + at]);
            const uint8_t c = planes[(size_t) r * K / 2 + k / 2];
            if (got[(size_t) r * K + k] != float_to_bf16_rn(kE2m1[c & 15] * s)) ++mismatch;
            if (got[(size_t) r * K + k + 1] != float_to_bf16_rn(kE2m1[c >> 4] * s)) ++mismatch;
        }
    }
    char what[160];
    std::snprintf(what, sizeof what, "nvfp4_bf16: %d x %d (bitwise E4M3FN scales incl. subnormals/signs): %zu mismatches",
                  rows, K, mismatch);
    check(mismatch == 0, what);
    cudaFree(d_in), cudaFree(d_out);
}

// grid_sample's bilinear taps (align_corners false, zero padding) of output index i of `size` over a table side of `side`
void taps(int i, int size, int side, int t[2], double w[2]) {
    const double src = ((double) i + 0.5) * side / size - 0.5, fl = std::floor(src);
    for (int o = 0; o < 2; ++o) {
        const int raw = (int) fl + o;
        w[o] = std::max(1.0 - std::fabs(src - fl - o), 0.0) * (raw >= 0 && raw <= side - 1 ? 1.0 : 0.0);
        t[o] = std::min(std::max(raw, 0), side - 1);
    }
}

void layernorm(std::vector<double>& row, const std::vector<float>& w, const std::vector<float>& b, double eps) {
    const size_t W = row.size();
    double mean = 0, var = 0;
    for (double v : row) mean += v;
    mean /= (double) W;
    for (double v : row) var += (v - mean) * (v - mean);
    const double inv = 1.0 / std::sqrt(var / (double) W + eps);
    for (size_t c = 0; c < W; ++c) row[c] = (row[c] - mean) * inv * w[c] + b[c];
}

// The reference's position row for raster patch r of a gh x gw frame. HF's MuseGlimmerVisionEmbeddings passes the grid as
// (t, w, h) to its interpolation helper, so raster index r reads table row (r / gh) resampled over gw and column (r % gh)
// over gh; `transposed` is the other reading (row r / gw over gh, column r % gw over gw).
std::vector<double> position(const std::vector<float>& table, int grid, int W, int gh, int gw, int r, bool transposed) {
    int ta[2], tb[2];
    double wa[2], wb[2];
    if (!transposed) {
        taps(r / gh, gw, grid, ta, wa);
        taps(r % gh, gh, grid, tb, wb);
    } else {
        taps(r / gw, gh, grid, ta, wa);
        taps(r % gw, gw, grid, tb, wb);
    }
    std::vector<double> p(W, 0.0);
    for (int u = 0; u < 2; ++u)
        for (int v = 0; v < 2; ++v)
            for (int c = 0; c < W; ++c) p[c] += (double) table[((size_t) ta[u] * grid + tb[v]) * W + c] * (wa[u] * wb[v]);
    return p;
}

void embed_case(int gh, int gw) {
    constexpr int grid = 32, W = 96;
    constexpr float eps = 1e-6f;
    const int n = gh * gw;
    std::mt19937 rng(11u + (unsigned) (gh * 64 + gw));
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> e((size_t) n * W), table((size_t) grid * grid * W), w(W), b(W);
    for (float& v : e) v = 0.1f * nd(rng);
    for (float& v : table) v = nd(rng);
    for (float& v : w) v = 1.f + 0.1f * nd(rng);
    for (float& v : b) v = 0.1f * nd(rng);
    std::vector<int32_t> order(n);
    std::iota(order.begin(), order.end(), 0);
    std::shuffle(order.begin(), order.end(), rng);   // rows in some window order, each naming its raster patch
    float *de = upload(e), *dt = upload(table), *dw = upload(w), *db = upload(b), *dx = nullptr;
    int32_t* dord = upload(order);
    CU(cudaMalloc(&dx, (size_t) n * W * 4));
    launch_embed(de, dord, dt, grid, dw, db, dx, n, W, gh, gw, eps, nullptr);
    CU(cudaDeviceSynchronize());
    const std::vector<float> x = download(dx, (size_t) n * W);
    double worst = 0, worst_other = 0;
    for (int i = 0; i < n; ++i) {
        const int r = order[i];
        for (int pass = 0; pass < 2; ++pass) {
            std::vector<double> row = position(table, grid, W, gh, gw, r, pass == 1);
            for (int c = 0; c < W; ++c) row[c] += e[(size_t) r * W + c];
            layernorm(row, w, b, eps);
            for (int c = 0; c < W; ++c) {
                const double d = std::fabs(row[c] - (double) x[(size_t) i * W + c]);
                (pass == 0 ? worst : worst_other) = std::max(pass == 0 ? worst : worst_other, d);
            }
        }
    }
    char what[160];
    std::snprintf(what, sizeof what, "position rows of a %d x %d grid in window order: max |diff| %.2e from the reference's reading",
                  gh, gw, worst);
    check(worst < 1e-4, what);
    std::snprintf(what, sizeof what, "the transposed reading is %.2e away, so the test tells the two apart", worst_other);
    if (gh != gw) check(worst_other > 1e-2, what);
    cudaFree(de), cudaFree(dt), cudaFree(dw), cudaFree(db), cudaFree(dx), cudaFree(dord);
}

void pool_case(int gh, int gw, int pool) {
    constexpr int W = 160;
    constexpr float eps = 1e-6f;
    const int n = gh * gw, ph = gh / pool, pw = gw / pool, cells = ph * pw / 4;
    std::mt19937 rng(7u + (unsigned) (gh * 64 + gw * 4 + pool));
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> x((size_t) n * W), w(W), b(W);
    for (float& v : x) v = 2.f * nd(rng) + 0.5f;
    for (float& v : w) v = 1.f + 0.2f * nd(rng);
    for (float& v : b) v = 0.2f * nd(rng);
    std::vector<int32_t> at(n);   // raster patch r's row in the window order
    std::iota(at.begin(), at.end(), 0);
    std::shuffle(at.begin(), at.end(), rng);
    float *dx = upload(x), *dw = upload(w), *db = upload(b);
    int32_t* dat = upload(at);
    uint16_t* dy = nullptr;
    CU(cudaMalloc(&dy, (size_t) cells * 4 * W * 2));
    CU(cudaMemset(dy, 0xff, (size_t) cells * 4 * W * 2));
    launch_post_pool_shuffle(dx, dat, dw, db, gh, gw, pool, W, eps, dy, nullptr);
    CU(cudaDeviceSynchronize());
    const std::vector<uint16_t> y = download(dy, (size_t) cells * 4 * W);
    size_t exact = 0, bad = 0;
    for (int pr = 0; pr < ph; ++pr)
        for (int pc = 0; pc < pw; ++pc) {
            std::vector<double> acc(W, 0.0);
            for (int dy = 0; dy < pool; ++dy)
                for (int dx = 0; dx < pool; ++dx) {
                    const int r = (pr * pool + dy) * gw + pc * pool + dx;
                    std::vector<double> row(x.begin() + (size_t) at[r] * W, x.begin() + (size_t) (at[r] + 1) * W);
                    layernorm(row, w, b, eps);
                    for (int c = 0; c < W; ++c) acc[c] += row[c];
                }
            const int m = (pr / 2) * (pw / 2) + pc / 2, q = (pr % 2) * 2 + pc % 2;
            for (int c = 0; c < W; ++c) {
                const double ref = acc[c] / (pool * pool);
                const float got = bf16_to_float(y[(size_t) m * 4 * W + (size_t) c * 4 + q]);
                const double step = std::ldexp(1.0, std::ilogb(std::max(std::fabs(ref), 1e-30)) - 7);   // one bf16 step at ref
                if (std::fabs(got - ref) <= 0.5 * step) ++exact;
                else if (!(std::fabs(got - ref) <= step)) ++bad;   // NaN fails too
            }
        }
    char what[200];
    std::snprintf(what, sizeof what,
                  "%d x %d grid, pool %d: %d merged rows of 4 x %d, every value in its place within one bf16 step of the double "
                  "reference (%zu of %zu rounded to nearest)",
                  gh, gw, pool, cells, W, exact, (size_t) cells * 4 * W);
    check(bad == 0, what);
    cudaFree(dx), cudaFree(dw), cudaFree(db), cudaFree(dat), cudaFree(dy);
}

void mx8_bf16_roundtrip_case() {
    constexpr int rows = 3, W = 128;
    constexpr float eps = 1e-5f;
    std::mt19937 rng(99);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> x((size_t) rows * W), lw(W), lb(W);
    for (float& v : x) v = nd(rng);
    for (float& v : lw) v = 1.f + 0.1f * nd(rng);
    for (float& v : lb) v = 0.1f * nd(rng);
    // Zero row to verify amax == 0 -> 0 path
    std::fill(x.begin() + (size_t) 2 * W, x.end(), 0.f);
    std::fill(lb.begin(), lb.end(), 0.f);  // keep row 2 exact zero after LN
    float *dx = upload(x), *dlw = upload(lw), *dlb = upload(lb);
    uint16_t* dy = nullptr;
    CU(cudaMalloc(&dy, (size_t) rows * W * 2));
    launch_ln_mx8_bf16(dx, dlw, dlb, rows, W, eps, dy, nullptr);
    CU(cudaDeviceSynchronize());
    const auto got_ln = download(dy, (size_t) rows * W);
    // Every value must be finite, row 2 must be exact 0, and non-zero rows must match double LN within E4M3 step (<= 1/8 + 1e-3).
    bool ok_ln = true;
    double max_rel = 0.0;
    for (int r = 0; r < rows; ++r) {
        std::vector<double> ref(x.begin() + (size_t) r * W, x.begin() + (size_t) (r + 1) * W);
        layernorm(ref, lw, lb, eps);
        for (int c = 0; c < W; ++c) {
            const float g = bf16_to_float(got_ln[(size_t) r * W + c]);
            if (!std::isfinite(g)) ok_ln = false;
            if (r == 2 && g != 0.f) ok_ln = false;
            if (r < 2 && std::fabs(ref[c]) > 0.25)
                max_rel = std::max(max_rel, std::fabs(g - ref[c]) / std::fabs(ref[c]));
        }
    }
    char what[160];
    std::snprintf(what, sizeof what, "ln_mx8_bf16: finite, exact zero row, max rel vs double LN %.4f (<= 0.12)", max_rel);
    check(ok_ln && max_rel <= 0.12, what);

    // launch_mx8_bf16 with bias + GELU vs plain MXFP8 value
    std::vector<float> bias(W, 0.25f);
    float* db = upload(bias);
    launch_mx8_bf16(dx, db, true, rows, W, W, dy, nullptr);
    CU(cudaDeviceSynchronize());
    const auto got_g = download(dy, (size_t) rows * W);
    bool ok_g = true;
    double max_abs_g = 0.0;
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < W; ++c) {
            const float v = x[(size_t) r * W + c] + bias[c];
            const double ref = 0.5 * v * std::erfc(-v / std::sqrt(2.0));
            const float g = bf16_to_float(got_g[(size_t) r * W + c]);
            if (!std::isfinite(g)) ok_g = false;
            max_abs_g = std::max(max_abs_g, std::fabs(g - ref));
        }
    }
    std::snprintf(what, sizeof what, "mx8_bf16 (bias+GELU): finite, max abs vs double %.4f (<= 0.25)", max_abs_g);
    check(ok_g && max_abs_g <= 0.25, what);
    cudaFree(dx), cudaFree(dlw), cudaFree(dlb), cudaFree(db), cudaFree(dy);
}

}  // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("skip: no GPU\n");
        return 77;
    }
    embed_case(8, 4);
    embed_case(6, 20);
    embed_case(24, 24);
    pool_case(8, 4, 2);    // a video group: 4 x 2 pooled patches, 2 x 1 merged rows
    {
        constexpr int width = 8960, count = width * 3;
        std::vector<float> x(count), bias(width);
        for (int i = 0; i < count; ++i) x[i] = (i % 73 - 36) / 12.f;
        for (int i = 0; i < width; ++i) bias[i] = (i % 31 - 15) / 16.f;
        float *dx = upload(x), *db = upload(bias);
        uint16_t* out = upload(std::vector<uint16_t>(count));
        launch_gelu_bf16(dx, out, count, nullptr, db, width);
        const auto got = download(out, count);
        double abs_max = 0, rel_max = 0;
        for (int i = 0; i < count; ++i) {
            x[i] += bias[i % width];
            const double ref = 0.5 * x[i] * std::erfc(-x[i] / std::sqrt(2.0));
            const double err = std::abs(bf16_to_float(got[i]) - ref);
            abs_max = std::max(abs_max, err);
            rel_max = std::max(rel_max, err / std::max(1e-5, std::abs(ref)));
        }
        std::printf("bias GELU vs double: max abs %g, max rel %g\n", abs_max, rel_max);
        check(abs_max < .009 && rel_max < .006, "GGUF vision bias and GELU");
        CU(cudaMemcpy(dx, x.data(), count * 4, cudaMemcpyHostToDevice));
        for (int j = 0; j < 3; ++j) launch_gelu_bf16(dx + j * width, out + j * width, width, nullptr);
        check(got == download(out, count), "biased rows match single-row GELU on bias-added input");
        cudaFree(dx);
        cudaFree(db);
        cudaFree(out);
    }
    pool_case(12, 20, 2);
    pool_case(4, 6, 1);    // a picture: no pooling, the shuffle alone
    mxfp8_bf16_case();
    nvfp4_bf16_case();
    mx8_bf16_roundtrip_case();
    std::printf("%s\n", failures ? "FAILED" : "all ok");
    return failures ? 1 : 0;
}
