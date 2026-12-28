// src/models/museglimmer/split_test.cpp - the split's sizing on the CPU: each layer's bytes from the pack's blk.N tensors and
// its cells (a global layer's at the context, a window layer's ring), the main card's fixed part, the rooms past the
// reserve and margin, the cut model::split_cut takes from them, and which card runs a layer.
#include "models/museglimmer/split.hpp"
#include "models/museglimmer/split_run.hpp"

#include "basalt/core/alloc_granule.hpp"
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/f16_bits.hpp"
#include "models/museglimmer/model.hpp"
#include "models/museglimmer/prompt.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace basalt::models::museglimmer;

namespace {
constexpr uint64_t kMiB = 1ull << 20;
constexpr uint64_t kGiB = 1ull << 30;
int fail = 0;
void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok" : "FAIL", what);
    std::fflush(stdout);   // a crash keeps the lines before it
    fail += !ok;
}
}  // namespace

int main() {
    // Fail each hand-off in turn. No consumer may run after a failed launch or wait.
    for (int n = 2; n <= kSplitCards; ++n) {
        bool ordered = true;
        for (int stop = 0; stop <= 2 * n + 1; ++stop) {
            int step = 0;
            auto launch = [&](int c) {
                ordered &= step == 2 * c;
                return step++ != stop;
            };
            auto wait = [&](int from, int to) {
                ordered &= step == 2 * from + 1 && to == (from + 1) % n;
                return step++ != stop;
            };
            const bool ok = launch_split(n, launch, wait);
            ordered &= ok == (stop == 2 * n + 1) && step == stop + !ok;
        }
        check(ordered, "only wait on submitted producers, including the return to the main card");
    }
    split_check(cudaSuccess, "copy");
    try {
        split_check(cudaErrorInvalidValue, "peer copy");
        check(false, "peer copy error was lost");
    } catch (const std::runtime_error& e) {
        std::printf("   %s\n", e.what());
        check(std::strstr(e.what(), "peer copy: ") != nullptr && std::strlen(e.what()) > std::strlen("peer copy: "),
              "peer copy error identifies the operation and the error");
    }
    {
        Pack weights;
        CardCut pair;
        pair.first = {0, 30};
        pair.devices = {0, 1};
        pair.n_layers = 52;
        check(stage_first_int8(weights, pair, 0, KvType::I8) && !stage_first_int8(weights, pair, 30, KvType::I8),
              "only the first card can stage in the spare NVFP4 buffers");
        for (KvType kv : {KvType::F16, KvType::F8, KvType::N4})
            check(!stage_first_int8(weights, pair, 0, kv), "split staging is limited to INT8 cells");
        weights.has_stq = true;
        check(!stage_first_int8(weights, pair, 0, KvType::I8), "STQ keeps its prompt workspace");
        weights.has_stq = false;
        weights.mx8 = true;
        check(!stage_first_int8(weights, pair, 0, KvType::I8), "MXFP8 has no packed NVFP4 down input");
        weights.mx8 = false;
        pair.devices[1] = 0;
        check(!stage_first_int8(weights, pair, 0, KvType::I8), "a repeated device is excluded");
        pair.first.push_back(44);
        pair.devices = {0, 1, 2};
        check(!stage_first_int8(weights, pair, 0, KvType::I8), "other split widths keep their existing attention");
    }
    Pack p;
    p.geo.n_layers = 4;
    p.geo.n_kv = 2;
    p.geo.hd = 64;
    p.geo.window = 128;
    p.geo.swa = {true, true, true, false};
    for (int l = 0; l < 4; ++l) {
        TensorRef t;
        t.name = "blk." + std::to_string(l) + ".ffn_up";
        t.bytes = 1000;
        p.tensors[t.name] = t;
        t.name = "blk." + std::to_string(l) + ".attn_qgkv";
        t.bytes = 500;
        p.tensors[t.name] = t;
    }
    TensorRef head;
    head.name = "output";
    head.bytes = 7777;
    p.tensors[head.name] = head;
    basalt::model::GpuCards c;
    c.mode = basalt::program::GpuMode::Split;
    c.cards.resize(2);
    c.cards[0].free = 2 * kSplitMargin + 100000;
    c.cards[1].free = kSplitMargin + 50000;
    const uint64_t cell = (uint64_t) kv_cell_bytes(KvType::F16, 2, 64);
    const uint64_t layer_alloc = basalt::core::cuda_malloc_bytes(1000) + basalt::core::cuda_malloc_bytes(500);
    const basalt::model::SplitSpec s = split_spec_of(p, 4096, KvType::F16, c, 3000, 200, kSplitMargin);
    check(s.layer.size() == 4 && s.layer[0] == layer_alloc + 2 * cell * 2208, "a window layer: its tensors and its ring (128 + 2048, whole 96s)");
    check(s.layer[3] == layer_alloc + 2 * cell * 4096, "a global layer: its tensors and its cells at the context");
    const basalt::model::SplitSpec sh = split_spec_of(p, 4096, KvType::F16, c, 3000, 200, kSplitMargin, /*kv_host_vmm=*/true);
    check(sh.layer[0] == s.layer[0] && sh.layer[3] == layer_alloc, "host-VMM split excludes global KV from VRAM layer bytes while keeping SWA rings");
    check(s.fixed.size() == 2 && s.fixed[0] == 3200 && s.fixed[1] == 200, "the main card's fixed part and each card's own");
    check(s.room[0] == 100000 && s.room[1] == 50000, "rooms past the reserve and the margin");
    CardCut cut;
    cut.first = {0, 3};
    cut.devices = {0, 1};
    cut.n_layers = 4;
    check(cut.split() && cut.card_of(2) == 0 && cut.card_of(3) == 1 && cut.end(0) == 3 && cut.end(1) == 4, "card_of and the ranges");
    CardCut one;
    one.n_layers = 4;
    check(!one.split() && one.card_of(3) == 0 && one.end(0) == 4, "one card runs every layer");

    // STQ dense split & scratch sizing checks (CPU only).
    {
        Pack ps;
        ps.has_stq = true;
        ps.geo.n_layers = 4;
        ps.geo.n_embd = 6656;
        ps.geo.n_ff = 19968;
        ps.geo.n_head = 32;
        ps.geo.n_kv = 2;
        ps.geo.hd = 128;
        ps.geo.window = 2048;
        ps.geo.n_vocab = 202048;
        ps.geo.swa = {true, true, true, false};
        for (int l = 0; l < 4; ++l) {
            auto add = [&](const char* proj, int64_t rows, int64_t K, int n) {
                TensorRef t;
                t.name = "blk." + std::to_string(l) + "." + proj + ".weight";
                t.section = "stq";
                t.type = 192 + (n - 24) / 2;
                t.rate_n = n;
                t.bytes = stq_pair_blob_bytes(rows, K, n);
                ps.tensors[t.name] = t;
            };
            add("attn_qgkv", 8704, 6656, 56);
            add("attn_output", 6656, 4096, 56);
            add("ffn_gate", 19968, 6656, 48);
            add("ffn_up", 19968, 6656, 48);
            add("ffn_down", 6656, 19968, 48);
        }
        const uint64_t expected_layer = basalt::core::cuda_malloc_bytes(stq_pair_blob_bytes(8704, 6656, 56)) +
                                        basalt::core::cuda_malloc_bytes(stq_pair_blob_bytes(6656, 4096, 56)) +
                                        2 * basalt::core::cuda_malloc_bytes(stq_pair_blob_bytes(19968, 6656, 48)) +
                                        basalt::core::cuda_malloc_bytes(stq_pair_blob_bytes(6656, 19968, 48));
        const basalt::model::SplitSpec ss = split_spec_of(ps, 8192, KvType::I8, c, 0, 0, kSplitMargin);
        const uint64_t gcell = (uint64_t) kv_cell_bytes(KvType::I8, 2, 128);
        check(ss.layer[3] == expected_layer + 2 * gcell * 8192, "STQ global layer bytes include all 5 STQ blobs + KV");
        const uint64_t pp_nv = PromptPath::bytes(ps.geo, false, false), pp_stq = PromptPath::bytes(ps.geo, false, true);
        check(pp_stq > pp_nv && (pp_stq - pp_nv) < 40 * (1ull << 20),
              "PromptPath::bytes aliases STQ activation scratch (< 40 MiB delta vs NVFP4)");
        check(PromptPath::bytes(ps.geo, false, true, 106496) == pp_stq,
              "the existing projection buffers cover 106496 INT8 cells");
        check(PromptPath::bytes(ps.geo, false, true, 262144) == pp_stq + (152ull << 20),
              "host staging reserves the excess of both FP16 planes at 256K");
        // plan_split_memory queries window-GEMM residency, so run this check only when a CUDA device is present.
        int ndev = 0;
        if (cudaGetDeviceCount(&ndev) == cudaSuccess && ndev > 0) {
            for (const auto kv : {KvType::I8, KvType::N4, KvType::F8}) {
                const auto workspace = [&](int64_t context) { return attach_bytes(ps, context, kv, 4, false); };
                const auto base = workspace(106496);
                check(workspace(262144) == base && workspace(1048576) == base,
                      "single-card device KV stages inside the projection buffers at every context");
            }
            check(attach_bytes(ps, 262144, KvType::I8, 1, false, kRows, true, 0) ==
                      attach_bytes(ps, 262144, KvType::I8, 1, false) + (168ull << 20),
                  "host INT8 still fits both decode slots in the prompt planes");
            const auto staging = [&](int sessions, int buffers) {
                return attach_bytes(ps, 196608, KvType::N4, sessions, false, kRows, true, buffers) -
                       attach_bytes(ps, 196608, KvType::N4, sessions, false, kRows, true, 0);
            };
            // Each N4 plane takes 27 MiB per window, rounded once per allocation to 2 MiB pages.
            check(staging(2, 2) == 4 * (54ull << 20), "each ping-pong buffer holds both 192K windows");
            check(staging(1, 2) == 4 * (28ull << 20), "a single session needs one window per buffer");
            check(staging(2, 1) == 2 * (28ull << 20), "the low-memory path keeps its one-window footprint");
            basalt::model::MemoryAsk ask;
            ask.req.gpus = c;
            ask.req.draft = false;
            ask.req.sessions = 1;
            ask.cards.resize(2);
            for (auto& card : ask.cards) card.free = card.total = 16ull << 30;
            ps.geo.context_length = 262144;
            for (const auto kv : {KvType::I8, KvType::N4, KvType::F8}) {
                basalt::model::MemoryPlan plan;
                plan_split_memory(ask, ps, 262144, kv, plan);
                const uint64_t expected = shared_bytes(ps.geo, 0, kv, 1, false, ps.has_stq);
                check(plan.cards.size() == 2 && plan.cards[0].workspace == expected,
                      "split workspace also stays bounded at 256K");
            }
        } else {
            cudaGetLastError();
        }
        check(stq_decode_scratch_bytes(64, 19968, 19968) > stq_decode_scratch_bytes(16, 19968, 19968),
              "stq_decode_scratch_bytes scales with batch window rows");
    }

    // An 8-bit (MXFP8) pack's split sizing (CPU only): a layer's bytes are its four matrices and its cells, and the
    // prompt path counts the 8-bit buffers.
    {
        Pack p8;
        p8.mx8 = true;
        p8.geo.n_layers = 4;
        p8.geo.n_embd = 6656;
        p8.geo.n_ff = 19968;
        p8.geo.n_head = 32;
        p8.geo.n_kv = 2;
        p8.geo.hd = 128;
        p8.geo.window = 2048;
        p8.geo.n_vocab = 202048;
        p8.geo.swa = {true, true, true, false};
        for (int l = 0; l < 4; ++l) {
            auto add = [&](const char* proj, int64_t rows, int64_t K) {
                TensorRef t;
                t.name = "blk." + std::to_string(l) + "." + proj + ".weight";
                t.type = kTypeMxfp8;
                t.bytes = mx8_bytes(rows, K);
                p8.tensors[t.name] = t;
            };
            add("attn_qgkv", 8704, 6656);
            add("attn_output", 6656, 4096);
            add("ffn_gate_up", 2 * 19968, 6656);
            add("ffn_down", 6656, 19968);
        }
        const uint64_t expected_layer = basalt::core::cuda_malloc_bytes(mx8_bytes(8704, 6656)) +
                                        basalt::core::cuda_malloc_bytes(mx8_bytes(6656, 4096)) +
                                        basalt::core::cuda_malloc_bytes(mx8_bytes(2 * 19968, 6656)) +
                                        basalt::core::cuda_malloc_bytes(mx8_bytes(6656, 19968));
        const basalt::model::SplitSpec s8 = split_spec_of(p8, 8192, KvType::I8, c, 0, 0, kSplitMargin);
        const uint64_t gcell = (uint64_t) kv_cell_bytes(KvType::I8, 2, 128);
        check(s8.layer[3] == expected_layer + 2 * gcell * 8192, "an 8-bit global layer: its four MXFP8 matrices and its cells");
        const uint64_t pp_nv = PromptPath::bytes(p8.geo, false, false), pp_mx = PromptPath::bytes(p8.geo, false, false, 0, true);
        check(pp_mx >= pp_nv + (uint64_t) kChunk * 19968 * 2, "PromptPath::bytes counts an 8-bit pack's fp16 SwiGLU rows");
    }

    // Wide-K (> kExl3MaxN = 8192) CPU PAIR1 reference parity: K = 19968 (ffn_down width), rows = 128, n = 48.
    {
        namespace cpu = basalt::kernels::cpu;
        constexpr int K = 19968, rows = 128, n = 48;
        const int tid = cpu::kStqPairTypeBase + (n - 24) / 2;
        std::mt19937 rng(42);
        std::vector<uint8_t> trellis((size_t) rows * K * n / 128u);
        for (size_t i = 0; i < trellis.size(); i += 4) {
            const uint32_t v = rng();
            std::memcpy(trellis.data() + i, &v, 4);
        }
        std::uniform_real_distribution<float> sd(0.5f, 1.25f);
        std::vector<uint16_t> suh(K), svh(rows);
        for (int i = 0; i < K; ++i) suh[(size_t) i] = basalt::kernels::f16_from_f32((rng() & 1 ? 1.f : -1.f) * sd(rng));
        for (int i = 0; i < rows; ++i) svh[(size_t) i] = basalt::kernels::f16_from_f32((rng() & 1 ? 1.f : -1.f) * sd(rng));
        std::normal_distribution<float> nd(0.f, 1.f);
        std::vector<float> x(2 * K);
        for (float& v : x) v = nd(rng);
        std::vector<float> y_f64(2 * rows), y_cpu(2 * rows);
        cpu::stq_dense_ref_f64(tid, trellis.data(), suh.data(), svh.data(), K, rows, x.data(), K, 2, y_f64.data(), rows);
        cpu::stq_dense_rows_cpu(cpu::exl3_isa(), tid, trellis.data(), suh.data(), svh.data(), K, rows, x.data(), K, 2,
                                y_cpu.data(), rows);
        double e2 = 0.0, r2 = 0.0;
        for (size_t i = 0; i < y_f64.size(); ++i) {
            const double d = (double) y_cpu[i] - (double) y_f64[i];
            e2 += d * d;
            r2 += (double) y_f64[i] * (double) y_f64[i];
        }
        const double rel = r2 > 0.0 ? std::sqrt(e2 / r2) : 0.0;
        const std::string msg = "wide-K (19968) CPU PAIR1 chunked SIMD matches f64 reference (rel=" + std::to_string(rel) + ")";
        check(rel < 5e-4, msg.c_str());
    }
    // Hybrid host-VMM floor: exact endpoints at 0/partial/full residency and 16-slot --kv-pool full budget check.
    {
        Pack mp;
        mp.geo.n_layers = 52;
        mp.geo.n_embd = 3072;
        mp.geo.n_head = 24;
        mp.geo.n_kv = 4;
        mp.geo.hd = 128;
        mp.geo.n_vocab = 200000;
        mp.geo.window = 512;
        mp.geo.swa.assign(52, true);
        int globals = 0;
        for (int l = 3; l < 52; l += 4) { mp.geo.swa[(size_t) l] = false; ++globals; }
        mp.geo.draft.layers = 4;
        mp.geo.draft.n_kv = 4;
        mp.geo.draft.hd = 128;
        mp.geo.draft.block = kRows;

        const uint64_t gran = 2 * kMiB;
        const int64_t ctx = 100003;
        const int sessions = 16;
        const int rows = 16;
        const KvType kv = KvType::F16;
        const auto s_dev = kv_floor_shape(mp, kv, ctx, sessions, true, rows, gran, 0, -1, true, false);
        const auto s_host = kv_floor_shape(mp, kv, ctx, sessions, true, rows, gran, 0, -1, true, true);
        const auto s_0 = kv_floor_shape(mp, kv, ctx, sessions, true, rows, gran, 0, -1, true, true, 0);
        const auto s_all = kv_floor_shape(mp, kv, ctx, sessions, true, rows, gran, 0, -1, true, true, globals);
        bool endpoints_ok = true;
        for (int64_t q : {int64_t(0), int64_t(1), int64_t(127), int64_t(511), int64_t(512), int64_t(2049), ctx}) {
            endpoints_ok &= s_0.plan.conv(q) == s_host.plan.conv(q);
            endpoints_ok &= s_all.plan.conv(q) == s_dev.plan.conv(q);
        }
        check(endpoints_ok, "hybrid kv_floor_shape matches host (0) and device (all) at every q");

        const auto s_8 = kv_floor_shape(mp, kv, ctx, sessions, true, rows, gran, 0, -1, true, true, 8);
        const uint64_t host_c = s_host.plan.conv(ctx);
        const uint64_t delta8 = s_8.plan.conv(ctx) - host_c;
        const uint64_t one_conv = 1 * kGiB;
        const uint64_t keep_free = 128 * kMiB;
        const uint64_t free_after_host = 512 * kMiB + (uint64_t) sessions * delta8;
        const uint64_t free_b = one_conv + free_after_host;
        std::vector<uint8_t> map;
        basalt::core::KvFloorShape fs = s_host;
        std::vector<basalt::core::KvFloorShape> fss = {fs};
        uint64_t extra = 0;
        std::string err;
        const int kept = assign_host_vmm_layers(mp, ctx, kv, true, rows, gran, sessions, free_b, one_conv,
                                                /*spare=*/keep_free, /*kv_floor=*/-1, /*kv_host_vmm=*/true, /*kv_host_vmm_auto=*/true,
                                                map, fs, fss, extra, err);
        const uint64_t mixed_c = fs.plan.conv(ctx);
        const uint64_t actual_room = free_after_host + host_c;
        const uint64_t full_need = (uint64_t) sessions * mixed_c;
        check(err.empty() && kept > 0 && kept < globals && full_need <= actual_room,
              "hybrid auto 16-slot --kv-pool full never double-credits first slot pages");
        std::printf("   16-slot auto: kept=%d/%d, full_need=%llu <= room=%llu\n", kept, globals,
                    (unsigned long long) full_need, (unsigned long long) actual_room);

        // auto keeps every global layer in VRAM exactly when the all-VRAM start fits: plan()'s sum and attach()'s pool budget.
        const uint64_t dev_c = s_dev.plan.conv(ctx);
        const uint64_t scratch = 1 * kGiB;
        const uint64_t conv_raw = kSessionOwn + kv_floor_shape(mp, kv, ctx, 1, true, rows, 0).plan.conv(ctx);
        const auto s_lone = kv_floor_shape(mp, kv, ctx, 1, true, rows, gran);
        const auto fits = [&](const basalt::core::KvFloorShape& shape, int64_t kv_floor, uint64_t free_bytes) {
            return device_kv_fits(shape, kv_floor, scratch, keep_free, conv_raw, free_bytes);
        };
        const uint64_t lone_edge = scratch + keep_free + kSessionOwn + dev_c + kSessionGraphs;
        check(fits(s_lone, 0, lone_edge) && !fits(s_lone, 0, lone_edge - 1) && !fits(s_lone, 0, 0),
              "auto stays all-VRAM down to the last byte of one conversation and its window graphs");
        check(!fits(s_lone, 0, scratch + keep_free + conv_raw), "auto counts the window graphs that attach asks for");
        check(fits(s_dev, 0, lone_edge), "auto's slots share the pool: one whole conversation is enough");
        const uint64_t full_edge = scratch + keep_free + kSessionOwn + (uint64_t) sessions * (dev_c + kSessionGraphs);
        check(fits(s_dev, -1, full_edge) && !fits(s_dev, -1, full_edge - 1), "auto spills when --kv-pool full does not fit in VRAM");

        // Once it spills, a lone slot keeps the layers that fit past the margin and puts only the rest in host memory.
        const auto lone_kept = [&](uint64_t free_bytes, uint64_t spare) {
            basalt::core::KvFloorShape lone = kv_floor_shape(mp, kv, ctx, 1, true, rows, gran, 0, -1, true, true);
            std::vector<basalt::core::KvFloorShape> lones = {lone};
            const int n = assign_host_vmm_layers(mp, ctx, kv, true, rows, gran, 1, free_bytes, one_conv, spare, 0, true, true, map, lone,
                                                 lones, extra, err);
            int in_host = 0;
            for (const uint8_t h : map) in_host += h;
            return err.empty() && in_host == globals - n ? n : -1;
        };
        // A spare counts towards the 256 MiB the prompt path keeps free, and nothing goes below the 256 MiB for what is not counted.
        const uint64_t planes = prefetch_bytes(mp.geo, kv, ctx);
        for (const auto& [spare, margin] : {std::pair{uint64_t(0), 256 * kMiB + planes}, std::pair{128 * kMiB, 128 * kMiB + planes},
                                            std::pair{1 * kGiB, planes}}) {
            const uint64_t edge8 = one_conv + std::max<uint64_t>(margin, 256 * kMiB) + delta8;
            check(lone_kept(edge8, spare) == 8 && lone_kept(edge8 - 1, spare) == 7, "a spilling auto leaves the prefetch planes' room and no more");
        }
        // --kv-pool full on two slots: whatever auto keeps, attach's budget (every slot's cells and window graphs) takes it.
        bool floors_ok = true;
        const uint64_t host2 = kv_floor_shape(mp, kv, ctx, 2, true, rows, gran, 0, -1, true, true).plan.conv(ctx);
        for (uint64_t x = 0; x <= 2048 * kMiB; x += 16 * kMiB) {
            basalt::core::KvFloorShape two = kv_floor_shape(mp, kv, ctx, 2, true, rows, gran, 0, -1, true, true);
            std::vector<basalt::core::KvFloorShape> twos = {two};
            const int n = assign_host_vmm_layers(mp, ctx, kv, true, rows, gran, 2, one_conv + x, one_conv, keep_free, -1, true, true, map, two,
                                                 twos, extra, err);
            if (n > 0 && 2 * (two.plan.conv(ctx) + kSessionGraphs) + kAutoUncounted + prefetch_room(mp.geo, kv, ctx, keep_free) > x + host2)
                floors_ok = false;
        }
        check(floors_ok, "auto --kv-pool full never keeps a layout attach refuses or one without the prefetch planes' room");
        check(lone_kept(one_conv, keep_free) == 0, "with no room past the host layout every global layer goes to host memory");

        // The model's cells: the planes take one global layer's K and V, and one running slot's whole context leaves the
        // prompt path's gate open (max(kPrefetchKeep, spare) free after the planes) whatever a spilling auto keeps.
        Pack real = mp;
        real.geo.n_kv = real.geo.draft.n_kv = 2;
        check(prefetch_bytes(real.geo, KvType::I8, 131072) == 68 * kMiB && prefetch_bytes(real.geo, KvType::I8, 262144) == 136 * kMiB &&
                  prefetch_bytes(real.geo, KvType::N4, 262144) == 72 * kMiB && prefetch_bytes(real.geo, KvType::F16, 262144) == 256 * kMiB,
              "the prefetch planes' bytes at 128K and 256K");
        check(least_spare(128 * kMiB, false, 0) == 128 * kMiB && least_spare(128 * kMiB, true, 40 * kMiB) == 104 * kMiB,
              "the spare auto counts on: half of what was asked with an image encoder, and the encoder's room");
        bool gate_ok = true;
        int most = 0;
        for (const KvType k : {KvType::I8, KvType::N4, KvType::F16})
            for (const int64_t cells : {int64_t(131072), int64_t(262144), int64_t(1048576)})
                for (const uint64_t spare : {uint64_t(0), 128 * kMiB, 1 * kGiB})
                    for (uint64_t x = 0; x <= 16 * kGiB; x += 64 * kMiB) {   // free beside the host layout and the spare
                        basalt::core::KvFloorShape mix = kv_floor_shape(real, k, cells, 1, true, rows, gran, 0, -1, true, true);
                        std::vector<basalt::core::KvFloorShape> mixes = {mix};
                        const uint64_t host_conv = mix.plan.conv(cells);
                        const int n = assign_host_vmm_layers(real, cells, k, true, rows, gran, 1, one_conv + x, one_conv, spare, 0, true,
                                                             true, map, mix, mixes, extra, err);
                        if (n == 0) continue;
                        most = std::max(most, n);
                        const uint64_t taken = mix.plan.conv(cells) - host_conv;
                        gate_ok &= err.empty() && x + spare >= taken + std::max(kPrefetchKeep, spare) + prefetch_bytes(real.geo, k, cells);
                    }
        check(gate_ok && most == globals, "one slot's prompt can prefetch beside every layout a spilling auto keeps");

        // A KV floor the card cannot hold: the refusal plan() returns and plan_memory() reports (--gpu-plan's `why`).
        const auto refusal = [&](bool spills, uint64_t free_bytes) {
            basalt::core::KvFloorShape two = kv_floor_shape(mp, kv, ctx, 2, true, rows, gran, 0, -1, true, spills);
            std::vector<basalt::core::KvFloorShape> twos = {two};
            const int n = assign_host_vmm_layers(mp, ctx, kv, true, rows, gran, 2, free_bytes, one_conv, keep_free, -1, spills, spills, map, two, twos,
                                                 extra, err);
            return n == 0 ? err : "kept " + std::to_string(n);
        };
        for (const bool spills : {false, true}) {   // the first slot's conversation is in one_conv
            const uint64_t second = spills ? host2 : dev_c;
            check(refusal(spills, one_conv + second).empty() && extra == second, "a KV floor that just fits starts");
            check(refusal(spills, one_conv + second - 1).find("--kv-pool full") != std::string::npos,
                  "a KV floor one byte short is refused by name");
        }
    }
    return fail ? 1 : 0;
}
