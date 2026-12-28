// src/models/museglimmer/prompt.cpp - the prompt path of a Muse Glimmer session (prompt.hpp).
#include "models/museglimmer/prompt.hpp"

#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/model/beside.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/dequant_bf16.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/window_gemm.hpp"
#include "basalt/prefill/fp4_dense.hpp"
#include "basalt/prefill/i8_gemm.hpp"
#include "basalt/prefill/moe_mxfp8.hpp"
#include "basalt/log.hpp"
#include "models/museglimmer/model.hpp"
#include "models/museglimmer/split_blas.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <tuple>

#include <cublas_v2.h>
#include <cublasLt.h>

namespace basalt::models::museglimmer {

namespace wg = basalt::kernels::wgemm;
namespace bk = basalt::kernels;
namespace fp4d = basalt::prefill::fp4_dense;
namespace mx = basalt::prefill::mxfp8;
namespace i8p = basalt::prefill::i8;

namespace {
enum class PrefillPath : uint8_t { Fp8 = 0, I8 = 1, Fp16 = 2 };

bool runtime_supports_fp8() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    int maj = 0, min = 0;
    if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess)
        return false;
    return maj > 8 || (maj == 8 && min >= 9);
}

// Default: INT8 IMMA on sm_86 (< 8.9) at compile or runtime; FP8 cublasLt on sm_89+.
// Override via BASALT_NATIVE_PREFILL=i8|fp16|fp8.
PrefillPath select_native_prefill() {
    const char* env = std::getenv("BASALT_NATIVE_PREFILL");
    if (env && *env != '\0') {
        if (std::strcmp(env, "fp16") == 0) return PrefillPath::Fp16;
        if (std::strcmp(env, "i8") == 0) return PrefillPath::I8;
        if (std::strcmp(env, "fp8") == 0)
            return (BASALT_CUDA_CC >= 89 && runtime_supports_fp8()) ? PrefillPath::Fp8 : PrefillPath::I8;
    }
    if constexpr (BASALT_CUDA_CC < 89) return PrefillPath::I8;
    return runtime_supports_fp8() ? PrefillPath::Fp8 : PrefillPath::I8;
}

int select_i8_group() {
    if (const char* env = std::getenv("BASALT_I8_GROUP")) {
        const int v = std::atoi(env);
        if (v == 32 || v == 64 || v == 128) return v;
    }
    return 128;
}
}  // namespace

struct PromptPath::Fp8Cache {
    struct Plan {
        cublasLtMatmulDesc_t desc = nullptr;
        cublasLtMatrixLayout_t ad = nullptr, bd = nullptr, cd = nullptr;
        cublasLtMatmulAlgo_t algo{};
        bool ok = false;
        void clear() {
            if (ad) cublasLtMatrixLayoutDestroy(ad), ad = nullptr;
            if (bd) cublasLtMatrixLayoutDestroy(bd), bd = nullptr;
            if (cd) cublasLtMatrixLayoutDestroy(cd), cd = nullptr;
            if (desc) cublasLtMatmulDescDestroy(desc), desc = nullptr;
            ok = false;
        }
        ~Plan() { clear(); }
    };
    cublasLtHandle_t lt = nullptr;
    std::map<std::tuple<int64_t, int64_t, int64_t, int64_t>, std::unique_ptr<Plan>> plans;

    void clear_plans() { plans.clear(); }
    ~Fp8Cache() {
        plans.clear();
        if (lt) cublasLtDestroy(lt);
    }
    bool init() { return lt != nullptr || cublasLtCreate(&lt) == CUBLAS_STATUS_SUCCESS; }
    Plan* get(int64_t M, int64_t N, int64_t K, int64_t ldC, const float* d_scale_w, const float* d_scale_a, size_t ws) {
        const auto key = std::make_tuple(M, N, K, ldC);
        auto it = plans.find(key);
        if (it != plans.end()) return it->second->ok ? it->second.get() : nullptr;
        auto pl = std::make_unique<Plan>();
        const cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
        const int8_t fast_acc = 1;
        bool ok = lt != nullptr &&
                  cublasLtMatmulDescCreate(&pl->desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS &&
                  cublasLtMatmulDescSetAttribute(pl->desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT)) == CUBLAS_STATUS_SUCCESS &&
                  cublasLtMatmulDescSetAttribute(pl->desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)) == CUBLAS_STATUS_SUCCESS &&
                  cublasLtMatmulDescSetAttribute(pl->desc, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fast_acc, sizeof(fast_acc)) == CUBLAS_STATUS_SUCCESS &&
                  cublasLtMatmulDescSetAttribute(pl->desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &d_scale_w, sizeof(d_scale_w)) == CUBLAS_STATUS_SUCCESS &&
                  cublasLtMatmulDescSetAttribute(pl->desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &d_scale_a, sizeof(d_scale_a)) == CUBLAS_STATUS_SUCCESS &&
                  cublasLtMatrixLayoutCreate(&pl->ad, CUDA_R_8F_E4M3, (uint64_t) K, (uint64_t) M, K) == CUBLAS_STATUS_SUCCESS &&
                  cublasLtMatrixLayoutCreate(&pl->bd, CUDA_R_8F_E4M3, (uint64_t) K, (uint64_t) N, K) == CUBLAS_STATUS_SUCCESS &&
                  cublasLtMatrixLayoutCreate(&pl->cd, CUDA_R_32F, (uint64_t) M, (uint64_t) N, ldC) == CUBLAS_STATUS_SUCCESS;
        cublasLtMatmulPreference_t pref = nullptr;
        ok = ok && cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS &&
             cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws)) == CUBLAS_STATUS_SUCCESS;
        cublasLtMatmulHeuristicResult_t heur{};
        int got = 0;
        ok = ok && cublasLtMatmulAlgoGetHeuristic(lt, pl->desc, pl->ad, pl->bd, pl->cd, pl->cd, pref, 1, &heur, &got) == CUBLAS_STATUS_SUCCESS && got > 0;
        if (pref) cublasLtMatmulPreferenceDestroy(pref);
        if (ok) pl->algo = heur.algo, pl->ok = true;
        else pl->clear();
        Plan* ret = pl->ok ? pl.get() : nullptr;
        plans.emplace(key, std::move(pl));
        return ret;
    }
};

// One allocation carved into the chunk's buffers; with no base it only counts, so the sizing and the allocation agree.
struct PromptPath::Carve {
    uint8_t* base = nullptr;
    size_t at = 0;
    template <class T>
    T* take(size_t n) {
        at = (at + 255) & ~(size_t) 255;
        T* p = base ? reinterpret_cast<T*>(base + at) : nullptr;
        at += n * sizeof(T);
        return p;
    }
};

void PromptPath::layout(Carve& c, const Geometry& g, bool drafter, bool has_stq, int64_t stage_cells, bool mx8,
                        size_t min_stage_bytes) {
    const size_t C = (size_t) prompt_chunk(g), E = (size_t) g.n_embd, qd = (size_t) g.n_head * g.hd, kd = (size_t) g.n_kv * g.hd, F = (size_t) g.n_ff;
    const bool use_draft = drafter && g.draft.layers > 0;
    io_ = c.take<int32_t>(2 * kChunk);
    // Device KV expands in slices that fit the two idle projection outputs.
    // Host VMM needs full planes and may also alias two decode slots here.
    const size_t min_floats = (min_stage_bytes + sizeof(float) - 1) / sizeof(float);
    const size_t plane = std::max({C * E, ((size_t) stage_cells * kd + 1) / 2, min_floats});
    stage_bytes_ = plane * sizeof(float);
    x_ = c.take<float>(C * E), tmp_ = c.take<float>(plane), mlp_ = c.take<float>(plane);
    // Lay out qp_, qg_, att_ contiguously with qp_ first: during attn_qgkv (writes qg_) and attn_output (reads att_)
    // qp_ is dead and holds STQ's single-matrix hi_in[0]; during the MLP all three (qp_ + qg_ + att_) are dead and hold
    // both hi_in[0..1] and hi_down, saving ~130 MiB per card without touching attention/MLP lifetimes.
    const size_t qp_at = (c.at + 255) & ~(size_t) 255;
    qp_ = c.take<float>(C * qd);
    const size_t qp_bytes = c.at - qp_at;
    qg_ = c.take<float>(C * (2 * qd + 2 * kd));
    att_ = c.take<float>(C * qd);
    const size_t attn_pool_bytes = c.at - qp_at;
    a4_ = a4d_ = mxa_ = mxh_ = nullptr, gs_ = gsd_ = nullptr, h16_ = nullptr, plan_ = nullptr;
    gate_ = up_ = hidden_ = nullptr, q8_ = nullptr, ids_ = bounds_ = nullptr;
    act16_ = w16_ = hidden16_ = nullptr, strip_g_ = strip_u_ = nullptr;
    act8_ = w8_ = hidden8_ = nullptr, fp8_scales_ = nullptr;
    w16_elems_ = 0, w8_bytes_ = 0, gu_strip_ = 0;
    const bool native_cublas = !mx8 && g.native && !g.hierarchical;
    if (mx8) {
        mxa_ = c.take<uint8_t>(mx::act_bytes((int64_t) C, (int64_t) std::max(E, qd)));
        mxh_ = c.take<uint8_t>(mx::act_bytes((int64_t) C, (int64_t) F));
        h16_ = c.take<uint16_t>(C * F);
        plan_ = c.take<int32_t>(4);
        plan_rows_ = 0;
    } else if (native_cublas) {
        const PrefillPath pmode = select_native_prefill();
        const bool compact_w8 = (pmode == PrefillPath::Fp8 || pmode == PrefillPath::I8);
        if (compact_w8) {
            act8_ = c.take<uint8_t>(C * std::max(E, qd));
            act16_ = nullptr;
        } else {
            act16_ = c.take<uint16_t>(C * std::max(E, qd));
            act8_ = reinterpret_cast<uint8_t*>(act16_);
        }
        const size_t want_gu_b = E * std::min<size_t>(F, 3328) * (compact_w8 ? 1u : 2u);
        const size_t dn_rows_fp8 = (((E + 3) / 4) + 63) & ~(size_t) 63;
        const size_t dn_rows_i8 = (((E + 5) / 6) + 127) & ~(size_t) 127;   // 1152 for E=6656: saves 5.7 MiB vs FP8
        const size_t dn_rows_fp16 = (((E + 2) / 3) + 63) & ~(size_t) 63;
        const size_t want_dn_b = (pmode == PrefillPath::I8) ? (F * std::min<size_t>(E, dn_rows_i8))
                                 : compact_w8 ? (F * std::min<size_t>(E, dn_rows_fp8))
                                              : (F * std::min<size_t>(E, dn_rows_fp16) * 2u);
        const size_t want_att_b = E * qd * (compact_w8 ? 1u : 2u);
        const size_t want_draft_b = (use_draft && !compact_w8) ? E * E * sizeof(uint16_t) : size_t(0);
        w8_bytes_ = std::max({want_att_b, want_gu_b, want_dn_b, want_draft_b, std::max({E, qd, F}) * 2u});
        w8_ = c.take<uint8_t>(w8_bytes_);
        w16_ = reinterpret_cast<uint16_t*>(w8_);
        w16_elems_ = w8_bytes_ / sizeof(uint16_t);
        if (pmode == PrefillPath::I8) {
            // Reserve group-major FP32 scale buffers inside base_ (still <= FP8 PromptPath::bytes()).
            const int gsz = select_i8_group();
            const size_t max_k = std::max({E, qd, F});
            const size_t max_act_sc = C * (max_k / (size_t) gsz);
            const size_t max_w_sc = std::max({(w8_bytes_ / E) * (E / (size_t) gsz),
                                              (w8_bytes_ / qd) * (qd / (size_t) gsz),
                                              (w8_bytes_ / F) * (F / (size_t) gsz)});
            i8_act_scales_ = c.take<float>(max_act_sc);
            i8_w_scales_ = c.take<float>(max_w_sc);
        }
        blas_ws_bytes_ = kNativeBlasWorkspace;
        blas_ws_ = c.take<uint8_t>(blas_ws_bytes_);
        zero_ = consts_dev_;
        fp8_scales_ = consts_dev_ ? consts_dev_ + 2 : nullptr;
        const size_t h16_bytes = (C * F * sizeof(uint16_t) + 255) & ~(size_t) 255;
        const size_t max_strip_w = std::max<size_t>(1, (compact_w8 ? w8_bytes_ : w16_elems_) / E);
        const size_t row_align = (pmode == PrefillPath::I8) ? 128u : 64u;
        size_t sg_bytes = 0;
        if (attn_pool_bytes > h16_bytes + 256 + 2 * C * row_align * sizeof(float)) {
            const size_t rem = attn_pool_bytes - h16_bytes - 256;
            size_t s = std::min({F, max_strip_w, rem / (2 * C * sizeof(float))});
            if (s >= row_align) s = (s / row_align) * row_align;
            const size_t n_strips = (F + s - 1) / s;
            const size_t even_s = (((F + n_strips - 1) / n_strips) + (row_align - 1)) & ~(row_align - 1);
            if (even_s <= s) s = even_s;
            gu_strip_ = (int64_t) std::max<size_t>(1, s);
            sg_bytes = (C * (size_t) gu_strip_ * sizeof(float) + 255) & ~(size_t) 255;
            hidden16_ = c.base ? reinterpret_cast<uint16_t*>(c.base + qp_at) : nullptr;
            strip_g_ = c.base ? reinterpret_cast<float*>(c.base + qp_at + h16_bytes) : nullptr;
            strip_u_ = c.base ? reinterpret_cast<float*>(c.base + qp_at + h16_bytes + sg_bytes) : nullptr;
        } else {
            size_t s = std::min(F, max_strip_w);
            if (s >= row_align) s = (s / row_align) * row_align;
            gu_strip_ = (int64_t) std::max<size_t>(1, s);
            sg_bytes = (C * (size_t) gu_strip_ * sizeof(float) + 255) & ~(size_t) 255;
            hidden16_ = c.take<uint16_t>(C * F);
            strip_g_ = c.take<float>(C * (size_t) gu_strip_);
            strip_u_ = c.take<float>(C * (size_t) gu_strip_);
        }
        if (2 * sg_bytes >= C * F) hidden8_ = reinterpret_cast<uint8_t*>(strip_g_);
        else hidden8_ = c.take<uint8_t>(C * F);
    } else if (g.native) {
        gate_ = c.take<float>(C * F), up_ = c.take<float>(C * F), hidden_ = c.take<float>(C * F);
        q8_ = c.take<uint8_t>(prefill::mmq::q8_bytes(C, std::max({F, E, qd})));
        ids_ = c.take<int32_t>((g.hierarchical ? 2 : 1) * C + 1), bounds_ = c.take<int32_t>(2);
    } else {
        a4_ = c.take<uint8_t>(fp4d::act_bytes((int64_t) C, (int64_t) std::max(E, qd)));
        a4d_ = c.take<uint8_t>(fp4d::act_bytes((int64_t) C, (int64_t) F));
        gs_ = c.take<float>(C), gsd_ = c.take<float>(C);
    }
    if (has_stq) {
        const int64_t max_e = (int64_t) std::max(E, qd);
        const size_t hi_in_one = C * (size_t) max_e * sizeof(uint16_t);
        const size_t hi_in_all = 2u * hi_in_one;
        const size_t hi_down_off = (hi_in_all + 255) & ~(size_t) 255;
        const size_t hi_down_bytes = C * F * sizeof(uint16_t);
        if (hi_in_one <= qp_bytes && hi_down_off + hi_down_bytes <= attn_pool_bytes) {
            stq_.max_rows = (int) C;
            stq_.max_e = max_e;
            stq_.max_f = (int64_t) F;
            stq_.hi_in = c.base ? reinterpret_cast<uint16_t*>(c.base + qp_at) : nullptr;
            stq_.hi_down = c.base ? reinterpret_cast<uint16_t*>(c.base + qp_at + hi_down_off) : nullptr;
            stq_.attn_pool_bytes = qp_bytes;
            stq_.mlp_pool_bytes = attn_pool_bytes;
            stq_.inv_in = c.take<float>(2u * C * (size_t) (max_e / 128));
            stq_.inv_down = c.take<float>(C * (F / 128));
            stq_.u_gu = c.take<float>(2u * C * (size_t) StqPromptScratch::kStripRows);
        } else {
            uint8_t* p = c.take<uint8_t>(stq_prompt_scratch_bytes((int) C, max_e, (int64_t) F));
            stq_prompt_scratch_init(stq_, p, (int) C, max_e, (int64_t) F);
        }
    } else {
        stq_ = StqPromptScratch{};
    }
    wb_ = native_cublas ? w16_ : nullptr;
    if (!native_cublas) blas_ws_ = nullptr, blas_ws_bytes_ = kBlasWorkspace, zero_ = nullptr;
    dacc_ = nullptr, dact_ = nullptr, cpos_ = nullptr;
    if (use_draft) {
        if (!wb_) wb_ = c.take<uint16_t>(E * E);   // the drafter's matrices (its fc blocks [E][E] the largest)
        if (!blas_ws_) blas_ws_ = c.take<uint8_t>(blas_ws_bytes_);
        if (!zero_) zero_ = consts_dev_;
        dacc_ = c.take<float>(C * E), dact_ = c.take<uint16_t>(C * E), cpos_ = c.take<int32_t>(C * 3);
    }
}

uint64_t PromptPath::bytes(const Geometry& g, bool drafter, bool has_stq, int64_t stage_cells, bool mx8,
                           size_t min_stage_bytes) {
    PromptPath p;
    Carve c;
    p.layout(c, g, drafter, has_stq, stage_cells, mx8, min_stage_bytes);
    return c.at;
}

void PromptPath::free_kv_prefetch() {
    if (kv_copy_) cudaStreamSynchronize(kv_copy_);
    if (kv_k_) {
        cudaFree(kv_k_);
        kv_k_ = nullptr;
    }
    if (kv_v_) {
        cudaFree(kv_v_);
        kv_v_ = nullptr;
    }
    kv_cap_ = 0;
}

PromptPath::PromptPath() = default;

PromptPath::~PromptPath() {
    for (cudaEvent_t e : {pace_[0], pace_[1]})
        if (e) cudaEventDestroy(e);
    free_kv_prefetch();
    if (kv_ready_) cudaEventDestroy(kv_ready_);
    if (kv_done_) cudaEventDestroy(kv_done_);
    if (kv_copy_) cudaStreamDestroy(kv_copy_);
    if (beside_) cudaStreamDestroy(beside_);
    if (staged_) cudaEventDestroy(staged_);
    for (cudaEvent_t e : {tap_sent_, tap_used_})
        if (e) cudaEventDestroy(e);
    if (io_h_) cudaFreeHost(io_h_);
    if (cpos_h_) cudaFreeHost(cpos_h_);
    if (blas_) cublasDestroy((cublasHandle_t) blas_);
    if (consts_dev_) cudaFree(consts_dev_);
    if (base_ && !m_->shared_region()) cudaFree(base_);
}

bool PromptPath::init(const MuseGlimmerModel& m, std::string& err) {
    m_ = &m;
    const bool use_draft = m.has_drafter();
    if (cudaMallocHost((void**) &io_h_, 2 * (size_t) kChunk * 4) != cudaSuccess ||
        (use_draft && cudaMallocHost((void**) &cpos_h_, 3 * (size_t) kChunk * 4) != cudaSuccess) ||
        cudaEventCreateWithFlags(&staged_, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&pace_[0], cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&pace_[1], cudaEventDisableTiming) != cudaSuccess) {
        cudaGetLastError();
        err = "out of memory for the prompt path's staging";
        return false;
    }
    int lo = 0, hi = 0;
    cudaDeviceGetStreamPriorityRange(&lo, &hi);
    if (cudaStreamCreateWithPriority(&beside_, cudaStreamNonBlocking, hi) != cudaSuccess) {
        cudaGetLastError();
        err = "cannot create the prompt path's stream";
        return false;
    }
    const bool native_cublas = !m.pack().mx8 && m.geo().native && !m.geo().hierarchical;
    if (m.geo().native && !native_cublas) {
        mmq_ = std::make_unique<prefill::mmq::Context>();
        if (!mmq_->reserve_fixup()) {
            err = "cannot reserve GGUF prompt MMQ workspace";
            return false;
        }
    }
    if (use_draft || native_cublas) {
        cublasHandle_t h = nullptr;
        if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS) {
            err = "cannot open cuBLAS for the prompt path";
            return false;
        }
        blas_ = h;
        int dev = 0;
        cudaGetDevice(&dev);
        if (use_draft && m.cut().split() && dev != m.device()) {   // [split] a later card: its products take the main card's algorithms
            main_bits_ = std::make_unique<MainCardBlas>();
            if (!main_bits_->init(m.device(), err)) return false;
            bool ok = cudaEventCreateWithFlags(&tap_sent_, cudaEventDisableTiming) == cudaSuccess;
            const core::OnDevice on(m.device());
            ok = ok && cudaEventCreateWithFlags(&tap_used_, cudaEventDisableTiming) == cudaSuccess;
            if (!ok) {
                cudaGetLastError();
                err = "cannot create the prompt path's tap events";
                return false;
            }
        }
        cublasSetMathMode(h, CUBLAS_DEFAULT_MATH);
        cublasSetPointerMode(h, CUBLAS_POINTER_MODE_DEVICE);   // the matrices' tensor scales are on the device
        const PrefillPath pmode = select_native_prefill();
        if (native_cublas) {
            if (pmode == PrefillPath::Fp8) {
                fp8_ = std::make_unique<Fp8Cache>();
                if (!fp8_->init()) {
                    fp8_.reset();
                    err = "cannot open cuBLASLt for the prompt path";
                    return false;
                }
                use_fp8_ = true;
            } else if (pmode == PrefillPath::I8) {
                use_i8_ = true;
            }
            if (use_i8_) i8_group_ = select_i8_group();
            basalt::log::info("basalt", "museglimmer: native prefill path = %s%s",
                              use_fp8_ ? "fp8" : use_i8_ ? "i8" : "fp16",
                              use_i8_ ? (" (group=" + std::to_string(i8_group_) + ")").c_str() : "");
        }
        // Keep cuBLAS/FP8 scalar constants outside base_ so shared vision workspaces cannot clobber them.
        const float consts[6] = {0.f, 1.f, 0.f, 1.f, 1.0f / 32.0f, 0.f};
        if (cudaMalloc((void**) &consts_dev_, sizeof(consts)) != cudaSuccess ||
            cudaMemcpy(consts_dev_, consts, sizeof(consts), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaStreamSynchronize(nullptr) != cudaSuccess) {
            cudaGetLastError();
            err = "cannot set the prompt path's device constants";
            return false;
        }
    }
    return unpark(err);
}

void PromptPath::park() {
    const bool free_base = base_ && !m_->shared_region();
    if (!free_base && !kv_k_ && !kv_v_) return;
    cudaDeviceSynchronize();   // every chunk's stream has finished with them
    free_kv_prefetch();
    if (free_base) {
        if (fp8_) fp8_->clear_plans();
        cudaFree(base_);
        base_ = nullptr;
    }
}

bool PromptPath::unpark(std::string& err) {
    if (base_) return true;
    const bool use_draft = m_->has_drafter();
    const bool has_stq = m_->pack().has_stq, mx8 = m_->pack().mx8;
    Carve c;
    const int64_t cells = m_->kv_host_vmm() ? host_vmm_stage_cells(m_->geo(), m_->context()) : 0;
    const size_t min_stage_bytes =
        (m_->kv_host_vmm() && !m_->cut().split() && m_->sessions() == 1)
            ? host_vmm_alias_bytes(m_->geo(), m_->context(), m_->kv_type())
            : 0;
    layout(c, m_->geo(), use_draft, has_stq, cells, mx8, min_stage_bytes);
    base_ = m_->shared_region();
    if (base_ && c.at > m_->shared_prompt_bytes()) {
        base_ = nullptr;
        err = "prompt path buffers exceed reserved prefix of shared vision region";
        return false;
    }
    if (!base_ && cudaMalloc(&base_, c.at) != cudaSuccess) {
        cudaGetLastError();
        base_ = nullptr;
        err = "out of memory for the prompt path's buffers";
        return false;
    }
    c = Carve{static_cast<uint8_t*>(base_)};
    layout(c, m_->geo(), use_draft, has_stq, cells, mx8, min_stage_bytes);
    if (fp8_) fp8_->clear_plans();
    return true;
}

const int32_t* PromptPath::positions(int rows, int64_t pos0, cudaStream_t st) {
    cudaEventSynchronize(staged_);
    for (int i = 0; i < rows; ++i) io_h_[kChunk + i] = (int32_t) (pos0 + i);
    cudaMemcpyAsync(io_ + kChunk, io_h_ + kChunk, (size_t) rows * 4, cudaMemcpyHostToDevice, st);
    cudaEventRecord(staged_, st);
    return io_ + kChunk;
}

void PromptPath::picture(const float* rows, int n, int64_t pos0, const std::vector<SegKv>& caches, cudaStream_t st, int l1) {
    const int E = m_->geo().n_embd;
    const int32_t* pos = positions(n, pos0, st);
    cudaMemcpyAsync(x_, rows, (size_t) n * E * 4, cudaMemcpyHostToDevice, st);
    cudaStreamSynchronize(st);   // `rows` may be pageable and go away after the call
    forward(0, l1 < 0 ? m_->geo().n_layers : l1, n, pos0, pos, caches, st, false);
}

void PromptPath::chunk(const int32_t* tokens, int rows, int64_t pos0, const std::vector<SegKv>& caches, cudaStream_t st, bool paced,
                       int l1) {
    const MuseGlimmerModel& m = *m_;
    const Geometry& g = m.geo();
    cudaEventSynchronize(staged_);
    for (int i = 0; i < rows; ++i) {
        io_h_[i] = tokens[i];
        io_h_[kChunk + i] = (int32_t) (pos0 + i);
    }
    cudaMemcpyAsync(io_, io_h_, (size_t) rows * 4, cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(io_ + kChunk, io_h_ + kChunk, (size_t) rows * 4, cudaMemcpyHostToDevice, st);
    cudaEventRecord(staged_, st);
    embed_tokens(m, io_, rows, x_, st);
    const int32_t* pos = io_ + kChunk;
    forward(0, l1 < 0 ? g.n_layers : l1, rows, pos0, pos, caches, st, paced);
}

// The drafter's products: the release's NVFP4 weights against bf16 rows on the BF16 tensor cores (cuBLAS, FP32
// accumulation) from the matrix's values written out as bf16 for the call (exact), its tensor scale applied to the sums.
void PromptPath::product(const Mat& w, float* y, int64_t ld, const void* act, int rows, cudaStream_t st) {
    const cublasHandle_t h = (cublasHandle_t) blas_;
    cublasSetStream(h, st);
    cublasSetWorkspace(h, blas_ws_, blas_ws_bytes_);
    cublasSetPointerMode(h, CUBLAS_POINTER_MODE_DEVICE);
    if (w.native() && w.type != 30 && !main_bits_ && w16_elems_ > 0 && (size_t) w.rows * (size_t) w.K > w16_elems_) {
        int64_t step = std::max<int64_t>(1, (int64_t) (w16_elems_ / (size_t) w.K));
        if (step >= 64) step &= ~(int64_t) 63;
        for (int64_t off = 0; off < w.rows; off += step) {
            const int64_t cur = std::min(step, w.rows - off);
            bk::dequant_bf16(w.type, w.w, off, cur, w.K, wb_, st);
            const cublasStatus_t e = cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, (int) cur, rows, (int) w.K, zero_ + 1, wb_, CUDA_R_16BF,
                                                  (int) w.K, act, CUDA_R_16BF, (int) w.K, zero_, y + off, CUDA_R_32F, (int) ld,
                                                  CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
            if (e != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("museglimmer prompt: cuBLAS status " + std::to_string((int) e));
        }
        return;
    }
    const uint16_t* wb = wb_;
    if (w.type == 30) wb = reinterpret_cast<const uint16_t*>(w.w);
    else if (w.native()) bk::dequant_bf16(w.type, w.w, 0, w.rows, w.K, wb_, st);
    else bk::nvfp4p::to_bf16(w.w, w.rows, w.K, wb_, st);
    if (main_bits_) {   // [split] a later card: the main card's algorithm
        if (!main_bits_->gemm(w.rows, rows, w.K, w.scale, wb, act, zero_, y, ld, blas_ws_, blas_ws_bytes_, st))
            throw std::runtime_error("museglimmer prompt: the main card's cuBLAS algorithm does not run on this card");
        return;
    }
    const cublasStatus_t e = cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, (int) w.rows, rows, (int) w.K, w.native() ? zero_ + 1 : w.scale, wb, CUDA_R_16BF,
                                          (int) w.K, act, CUDA_R_16BF, (int) w.K, zero_, y, CUDA_R_32F, (int) ld,
                                          CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    if (e != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("museglimmer prompt: cuBLAS status " + std::to_string((int) e));
}

void PromptPath::mul_native_slice(const Mat& mat, int64_t r0, int64_t n_rows, const uint16_t* act16, const float* act_f32,
                                  float* y, int64_t ld, int rows, cudaStream_t st) {
    if (n_rows <= 0 || rows <= 0) return;
    const cublasHandle_t h = (cublasHandle_t) blas_;
    cublasSetStream(h, st);
    cublasSetWorkspace(h, blas_ws_, blas_ws_bytes_);
    cublasSetPointerMode(h, CUBLAS_POINTER_MODE_HOST);
    const float alpha = mat.gguf_scale, beta = 0.0f;
    if (mat.type == 30) {
        if (!act_f32) throw std::runtime_error("museglimmer prompt: BF16 down projection is not supported on fp16 path");
        if ((size_t) rows * (size_t) mat.K <= w16_elems_) {
            bk::f32_to_bf16_bulk(act_f32, w16_, (int64_t) rows * mat.K, st);
            const uint16_t* wptr = reinterpret_cast<const uint16_t*>(mat.w) + (size_t) r0 * (size_t) mat.K;
            const cublasStatus_t e = cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, (int) n_rows, rows, (int) mat.K, &alpha, wptr,
                                                  CUDA_R_16BF, (int) mat.K, w16_, CUDA_R_16BF, (int) mat.K, &beta, y, CUDA_R_32F,
                                                  (int) ld, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
            if (e != CUBLAS_STATUS_SUCCESS)
                throw std::runtime_error("museglimmer prompt: cuBLAS BF16 status " + std::to_string((int) e));
            return;
        }
        throw std::runtime_error("museglimmer prompt: BF16 activation slice exceeds scratch");
    }
    const size_t rb = bk::iq_row_bytes(mat.type, mat.K);
    int64_t step = std::max<int64_t>(1, (int64_t) (w16_elems_ / (size_t) mat.K));
    if (step >= 64) step &= ~(int64_t) 63;
    const int n_pad = (rows + 7) & ~7;
    const int n_gemm = n_pad <= prompt_chunk(m_->geo()) ? n_pad : rows;
    for (int64_t off = 0; off < n_rows; off += step) {
        const int64_t cur = std::min(step, n_rows - off);
        const uint8_t* src = mat.w + (size_t) (r0 + off) * rb;
        bk::iq_dequant_f16(mat.type, src, cur * mat.K, w16_, st, nullptr);
        const cublasStatus_t e = cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, (int) cur, n_gemm, (int) mat.K, &alpha, w16_,
                                              CUDA_R_16F, (int) mat.K, act16, CUDA_R_16F, (int) mat.K, &beta, y + off, CUDA_R_32F,
                                              (int) ld, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        if (e != CUBLAS_STATUS_SUCCESS)
            throw std::runtime_error("museglimmer prompt: cuBLAS FP16 status " + std::to_string((int) e));
    }
}

void PromptPath::mul_native_fp8_slice(const Mat& mat, int64_t r0, int64_t n_rows, const uint8_t* act8, const float* act_f32,
                                      float* y, int64_t ld, int rows, cudaStream_t st) {
    if (n_rows <= 0 || rows <= 0) return;
    if (mat.type == 30) {
        mul_native_slice(mat, r0, n_rows, nullptr, act_f32, y, ld, rows, st);
        return;
    }
    const size_t rb = bk::iq_row_bytes(mat.type, mat.K);
    int64_t step = std::max<int64_t>(1, (int64_t) (w8_bytes_ / (size_t) mat.K));
    if (step >= 64) step &= ~(int64_t) 63;
    const int n_pad = (rows + 15) & ~15;
    const int n_gemm = n_pad <= prompt_chunk(m_->geo()) ? n_pad : rows;
    const float alpha = mat.gguf_scale, beta = 0.0f;
    const float* d_scale_a = fp8_scales_ + 1;
    const float* d_scale_w = fp8_scales_ + 2;
    for (int64_t off = 0; off < n_rows; off += step) {
        const int64_t cur = std::min(step, n_rows - off);
        const uint8_t* src = mat.w + (size_t) (r0 + off) * rb;
        bk::iq_dequant_fp8_x32(mat.type, src, cur * mat.K, w8_, st, nullptr);
        Fp8Cache::Plan* pl = fp8_->get(cur, n_gemm, mat.K, ld, d_scale_w, d_scale_a, blas_ws_bytes_);
        if (!pl) throw std::runtime_error("museglimmer prompt: cublasLt FP8 plan unavailable");
        const cublasStatus_t e = cublasLtMatmul(fp8_->lt, pl->desc, &alpha, w8_, pl->ad, act8, pl->bd, &beta,
                                                y + off, pl->cd, y + off, pl->cd, &pl->algo, blas_ws_, blas_ws_bytes_, st);
        if (e != CUBLAS_STATUS_SUCCESS)
            throw std::runtime_error("museglimmer prompt: cublasLt FP8 status " + std::to_string((int) e));
    }
}

void PromptPath::mul_native_i8_slice(const Mat& mat, int64_t r0, int64_t n_rows, const int8_t* act8, const float* act_scales,
                                     const float* act_f32, float* y, int64_t ld, int rows, cudaStream_t st,
                                     const uint16_t* act16) {
    if (n_rows <= 0 || rows <= 0) return;
    if (mat.type == 30) {
        if (act_f32) {
            mul_native_slice(mat, r0, n_rows, nullptr, act_f32, y, ld, rows, st);
            return;
        }
        if (!act16) throw std::runtime_error("museglimmer prompt: BF16 projection missing activation source");
        const cublasHandle_t h = (cublasHandle_t) blas_;
        cublasSetStream(h, st);
        cublasSetWorkspace(h, blas_ws_, blas_ws_bytes_);
        cublasSetPointerMode(h, CUBLAS_POINTER_MODE_HOST);
        const float alpha = mat.gguf_scale, beta = 0.0f;
        const int64_t tok_step = std::max<int64_t>(1, (int64_t) (w16_elems_ / (size_t) mat.K));
        const uint16_t* wptr = reinterpret_cast<const uint16_t*>(mat.w) + (size_t) r0 * (size_t) mat.K;
        for (int64_t t0 = 0; t0 < rows; t0 += tok_step) {
            const int64_t cur = std::min(tok_step, (int64_t) rows - t0);
            f16_to_bf16_bulk(act16 + (size_t) t0 * (size_t) mat.K, w16_, cur * mat.K, st);
            const cublasStatus_t e = cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, (int) n_rows, (int) cur, (int) mat.K,
                                                  &alpha, wptr, CUDA_R_16BF, (int) mat.K, w16_, CUDA_R_16BF,
                                                  (int) mat.K, &beta, y + (size_t) t0 * (size_t) ld, CUDA_R_32F,
                                                  (int) ld, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
            if (e != CUBLAS_STATUS_SUCCESS)
                throw std::runtime_error("museglimmer prompt: cuBLAS BF16 status " + std::to_string((int) e));
        }
        return;
    }
    if (mat.K % 256 != 0 || (rows > i8p::kGemvMaxT && (n_rows % 128 != 0 || mat.K % 128 != 0)))
        throw std::runtime_error("museglimmer prompt: i8 slice shape not aligned (" + std::to_string(n_rows) + "x" +
                                 std::to_string(mat.K) + ", rows=" + std::to_string(rows) + ")");
    const size_t rb = bk::iq_row_bytes(mat.type, mat.K);
    int64_t step = std::max<int64_t>(1, (int64_t) (w8_bytes_ / (size_t) mat.K));
    if (rows > i8p::kGemvMaxT && step >= 128) step &= ~(int64_t) 127;
    if (rows > i8p::kGemvMaxT && step < 128)
        throw std::runtime_error("museglimmer prompt: w8 scratch too small for i8 128-row tile");
    for (int64_t off = 0; off < n_rows; off += step) {
        const int64_t cur = std::min(step, n_rows - off);
        const uint8_t* src = mat.w + (size_t) (r0 + off) * rb;
        bk::iq_dequant_i8_group(mat.type, src, cur, mat.K, i8_group_, reinterpret_cast<int8_t*>(w8_), i8_w_scales_, st,
                                nullptr, mat.gguf_scale);
        i8p::gemm_group(reinterpret_cast<const int8_t*>(w8_), i8_w_scales_, cur, mat.K, act8, act_scales, rows,
                        i8_group_, y + off, ld, st);
    }
}

void PromptPath::forward(int l0, int l1, int rows, int64_t pos0, const int32_t* pos, const std::vector<SegKv>& caches,
                         cudaStream_t st, bool paced) {
    const MuseGlimmerModel& m = *m_;
    const Geometry& g = m.geo();
    const bool mx8 = m.pack().mx8;
    const int E = g.n_embd;
    const int64_t qd = (int64_t) g.n_head * g.hd, kd = (int64_t) g.n_kv * g.hd, QG = 2 * qd + 2 * kd, F = g.n_ff;
    bk::PdlScope pdl(m.pack().has_stq, true);
    // a layer's attention input, its norm on the card of the layer before (model.cpp): the next layer's at a layer's end
    const auto attn_input = [&](int l) {
        if (g.native) bk::rms_norm_rows(x_, m.layer(l).attn_norm, tmp_, rows, E, g.rms_eps, st);
        else if (mx8 || m.layer(l).stq_qgkv.blob) stq_rms_norm_f32(x_, m.layer(l).attn_norm, g.rms_eps, rows, E, tmp_, st);
        else fp4d::rms_norm_quantize(x_, m.layer(l).attn_norm, g.rms_eps, rows, E, a4_, gs_, nullptr, st);
    };
    if (l0 == 0) attn_input(0);
    // an 8-bit pack: the rows of this call as the one dense matrix of the block-scaled product, its plan written when
    // the rows change
    if (mx8 && rows != plan_rows_) {
        const int32_t bounds[2] = {0, rows};
        cudaMemcpyAsync(plan_, bounds, sizeof bounds, cudaMemcpyHostToDevice, st);   // pageable: copied before the call returns
        mx::plan_blocks(plan_, 1, plan_ + 2, st);
        plan_rows_ = rows;
    }
    const auto one = [&](const Mat& w, const void* act) {   // w times the MXFP8 planes of `rows` rows in `act`
        mx::Product p;
        p.base = w.w, p.w_rows = w.rows, p.w_cols = w.K, p.n = 1;
        p.act = act, p.act_rows = rows, p.bounds = plan_, p.blk_off = plan_ + 2, p.blocks = mx::max_blocks(rows, 1);
        return p;
    };
    const bool native_cublas = !mx8 && g.native && !g.hierarchical;
    const bool native_mmq = !mx8 && g.native && g.hierarchical;
    const int grid = g.hierarchical ? prompt_chunk(g) : ((rows + 7) & ~7);
    const int shift = g.hierarchical ? (int) (pos0 % grid) : 0;
    int32_t* ids = ids_;
    if (native_mmq) {
        prefill::mmq::iota(ids_, grid + 1, st);
        if (g.hierarchical && shift) {
            prefill::mmq::iota(ids_ + grid, grid + 1, st);
            ids += grid - shift;
        }
        cudaMemsetAsync(bounds_, 0, sizeof(int32_t), st);
        cudaMemcpyAsync(bounds_ + 1, ids_ + (ids == ids_ ? grid : 2 * grid), sizeof(int32_t), cudaMemcpyDeviceToDevice, st);
    }
    const auto mul = [&](const Mat& mat, float* x, float* y, int64_t ld) {
        // BF16 and scaled NVFP4 need packed rows. Q/G/K/V share a wider row before the MLP uses gate_.
        const bool packed = mat.type == 30 || mat.gguf_scale != 1.0f;
        float* dst = packed && ld != mat.rows ? gate_ : y;
        if (mat.type == 30) {
            bk::bf16_rows_dot(x, reinterpret_cast<const uint16_t*>(mat.w), dst, rows, mat.rows, mat.K, st);
        } else {
            namespace mmq = prefill::mmq;
            if (grid > rows) cudaMemsetAsync(x + rows * mat.K, 0, (grid - rows) * mat.K * sizeof(float), st);
            mmq::quantize(x, ids == ids_ ? nullptr : ids, q8_, mat.type, mat.K, mat.K, grid, st);
            mmq::Product p;
            p.w = mat.w, p.type = mat.type, p.w_rows = mat.rows, p.w_cols = mat.K;
            p.expert_bytes = mmq::matrix_bytes(mat.type, mat.rows, mat.K);
            p.n = 1, p.xq = q8_, p.bounds = bounds_, p.ids = ids, p.total_rows = p.max_rows = grid;
            p.dst = dst, p.ld_dst = packed ? mat.rows : ld;
            mmq_->run(p, st);
            if (mat.gguf_scale != 1.0f) bk::scale_inplace(dst, rows * mat.rows, mat.gguf_scale, st);
        }
        if (dst != y) {
            const size_t width = mat.rows * sizeof(float);
            if (cudaMemcpy2DAsync(y, ld * sizeof(float), dst, width, width, rows, cudaMemcpyDeviceToDevice, st) != cudaSuccess)
                throw std::runtime_error("museglimmer prompt: failed to interleave attention rows");
        }
    };
    // Async DMA prefetch of `[0 .. pos0)` raw host-VMM global KV behind intervening layers/GEMMs.
    const bool use_kv_prefetch = m.kv_host_vmm() && pos0 > 0 && !m.cut().split();
    const uint64_t kv_keep = std::max<uint64_t>(kPrefetchKeep, m.pool_spare(0));
    const auto ensure_kv_buf = [&](size_t need_bytes) -> bool {
        if (!use_kv_prefetch || need_bytes == 0) return false;
        if (need_bytes <= kv_cap_) return kv_k_ && kv_v_ && kv_copy_ && kv_ready_ && kv_done_;
        if (kv_k_ || kv_v_) {
            cudaStreamSynchronize(st);
            free_kv_prefetch();
        }
        size_t free_b = 0, total_b = 0;
        if (core::gpu_mem_info(&free_b, &total_b) != cudaSuccess || free_b <= kv_keep ||
            need_bytes * 2 > free_b - kv_keep)
            return false;
        if (!kv_copy_) {
            if (cudaStreamCreateWithFlags(&kv_copy_, cudaStreamNonBlocking) != cudaSuccess ||
                cudaEventCreateWithFlags(&kv_ready_, cudaEventDisableTiming) != cudaSuccess ||
                cudaEventCreateWithFlags(&kv_done_, cudaEventDisableTiming) != cudaSuccess) {
                cudaGetLastError();
                return false;
            }
        }
        const size_t alloc_b = std::min((size_t) (free_b - kv_keep) / 2, need_bytes + need_bytes / 4);
        if (cudaMalloc((void**) &kv_k_, alloc_b) != cudaSuccess || cudaMalloc((void**) &kv_v_, alloc_b) != cudaSuccess) {
            cudaGetLastError();
            free_kv_prefetch();
            return false;
        }
        kv_cap_ = alloc_b;
        return true;
    };
    const auto next_global = [&](int from) {
        for (int k = from; k < l1; ++k)
            if (m.layer_host_vmm(k)) return k;
        return l1;
    };
    int prefetched_l = -1;
    const auto start_prefetch = [&](int gl) {
        if (!use_kv_prefetch || gl >= l1) return;
        const LayerShape& gs = m.layer(gl).sh;
        const int64_t cb = (int64_t) kv_cell_bytes(m.layer_kv_type(gl), gs.n_kv, gs.hd);
        const SegKv& gk = caches[(size_t) gl];
        if (cb <= 0 || gk.cap < pos0 + rows || (gk.cs && gk.cs != cb) || (gk.vcs && gk.vcs != cb)) return;
        const size_t need_bytes = (size_t) (pos0 + rows) * (size_t) cb;
        if (!ensure_kv_buf(need_bytes)) return;
        const size_t pfx_bytes = (size_t) pos0 * (size_t) cb;
        if (cudaEventRecord(kv_ready_, st) == cudaSuccess &&
            cudaStreamWaitEvent(kv_copy_, kv_ready_, 0) == cudaSuccess &&
            cudaMemcpyAsync(kv_k_, gk.k, pfx_bytes, cudaMemcpyDefault, kv_copy_) == cudaSuccess &&
            cudaMemcpyAsync(kv_v_, gk.v, pfx_bytes, cudaMemcpyDefault, kv_copy_) == cudaSuccess &&
            cudaEventRecord(kv_done_, kv_copy_) == cudaSuccess) {
            prefetched_l = gl;
        } else {
            cudaGetLastError();
        }
    };
    if (use_kv_prefetch) start_prefetch(next_global(l0));
    constexpr int kSlice = 4;
    for (int l = l0; l < l1; ++l) {
        if (paced && l % kSlice == 0) {
            const int i = l / kSlice;
            if (i >= 2) cudaEventSynchronize(pace_[i % 2]);
            model::beside_take(((int64_t) rows * std::min(kSlice, g.n_layers - l) + g.n_layers - 1) / g.n_layers);
        }
        const LayerWeights& w = m.layer(l);
        const LayerShape& s = w.sh;
        if (native_cublas) {
            if (use_fp8_) {
                const int n_pad = std::min(prompt_chunk(g), (rows + 15) & ~15);
                f32_to_fp8_dynamic(tmp_, act8_, reinterpret_cast<uint32_t*>(fp8_scales_), fp8_scales_ + 1, (int64_t) rows * E, st);
                if (n_pad > rows) cudaMemsetAsync(act8_ + (size_t) rows * E, 0, (size_t) (n_pad - rows) * E, st);
                mul_native_fp8_slice(w.q, 0, qd, act8_, tmp_, qg_, QG, rows, st);
                mul_native_fp8_slice(w.attn_gate, 0, qd, act8_, tmp_, qg_ + qd, QG, rows, st);
                mul_native_fp8_slice(w.k, 0, kd, act8_, tmp_, qg_ + 2 * qd, QG, rows, st);
                mul_native_fp8_slice(w.v, 0, kd, act8_, tmp_, qg_ + 2 * qd + kd, QG, rows, st);
            } else if (use_i8_) {
                auto* a8 = reinterpret_cast<int8_t*>(act8_);
                i8p::quantize_group(tmp_, i8p::In::F32, rows, E, E, i8_group_, a8, i8_act_scales_, st);
                mul_native_i8_slice(w.q, 0, qd, a8, i8_act_scales_, tmp_, qg_, QG, rows, st);
                mul_native_i8_slice(w.attn_gate, 0, qd, a8, i8_act_scales_, tmp_, qg_ + qd, QG, rows, st);
                mul_native_i8_slice(w.k, 0, kd, a8, i8_act_scales_, tmp_, qg_ + 2 * qd, QG, rows, st);
                mul_native_i8_slice(w.v, 0, kd, a8, i8_act_scales_, tmp_, qg_ + 2 * qd + kd, QG, rows, st);
            } else {
                const int n_pad = std::min(prompt_chunk(g), (rows + 7) & ~7);
                f32_to_f16_clamped(tmp_, act16_, (int64_t) rows * E, st);
                if (n_pad > rows) cudaMemsetAsync(act16_ + (size_t) rows * E, 0, (size_t) (n_pad - rows) * E * sizeof(uint16_t), st);
                mul_native_slice(w.q, 0, qd, act16_, tmp_, qg_, QG, rows, st);
                mul_native_slice(w.attn_gate, 0, qd, act16_, tmp_, qg_ + qd, QG, rows, st);
                mul_native_slice(w.k, 0, kd, act16_, tmp_, qg_ + 2 * qd, QG, rows, st);
                mul_native_slice(w.v, 0, kd, act16_, tmp_, qg_ + 2 * qd + kd, QG, rows, st);
            }
        } else if (native_mmq) {
            mul(w.q, tmp_, qg_, QG);
            mul(w.attn_gate, tmp_, qg_ + qd, QG);
            mul(w.k, tmp_, qg_ + 2 * qd, QG);
            mul(w.v, tmp_, qg_ + 2 * qd + kd, QG);
        } else if (mx8) {
            mx::quantize_tokens(tmp_, rows, E, E, mxa_, st);
            mx::Product p = one(w.qgkv, mxa_);
            p.dst = qg_, p.ld_dst = QG;
            mx::run(p, st);
        } else if (w.stq_qgkv.blob) stq_prompt_gemm(dense_of(w.stq_qgkv), tmp_, false, qg_, QG, rows, stq_, st);
        else fp4d::product(w.qgkv.w, w.qgkv.scale, QG, E, a4_, gs_, rows, qg_, QG, false, st);
        Prep p;
        p.q = qg_, p.k = qg_ + 2 * qd, p.v = qg_ + 2 * qd + kd, p.ldq = p.ldk = p.ldv = QG, p.pos = pos;
        p.q_scale = g.q_scale / std::sqrt((float) g.hd), p.rope = w.rope, p.eps = g.rms_eps, p.sh = s, p.kv_type = m.layer_kv_type(l);
        p.q_out = qp_;
        p.kv.c[0] = caches[(size_t) l];
        attn_prep(p, rows, st);
        AttnPrompt a;
        a.q = qp_, a.pos0 = pos0, a.gate = qg_ + qd, a.ld_gate = QG, a.sh = s, a.kv_type = m.layer_kv_type(l), a.kv = caches[(size_t) l];
        a.out = att_;
        const bool stage_host = m.layer_host_vmm(l) && s.window == 0;
        const bool used_prefetch = stage_host && prefetched_l == l;
        if (used_prefetch) {
            const int64_t cb = (int64_t) kv_cell_bytes(a.kv_type, s.n_kv, s.hd);
            const size_t pfx_bytes = (size_t) pos0 * (size_t) cb;
            const size_t tail_bytes = (size_t) rows * (size_t) cb;
            cudaStreamWaitEvent(st, kv_done_, 0);
            cudaMemcpyAsync(kv_k_ + pfx_bytes, static_cast<const uint8_t*>(a.kv.k) + pfx_bytes, tail_bytes,
                            cudaMemcpyDefault, st);
            cudaMemcpyAsync(kv_v_ + pfx_bytes, static_cast<const uint8_t*>(a.kv.v) + pfx_bytes, tail_bytes,
                            cudaMemcpyDefault, st);
            a.kv.k = kv_k_;
            a.kv.v = kv_v_;
            a.kv.cap = pos0 + rows;
            a.kv.cs = a.kv.vcs = cb;
            prefetched_l = -1;
        }
        const bool first = stage_first_int8(m.pack(), m.cut(), l0, a.kv_type);
        const bool need_stage = (stage_host && !used_prefetch) ||
                                (a.kv_type != KvType::F16 && (!m.cut().split() || first) && rows >= 128 && pos0 + rows >= 4096);
        a.host_vmm = stage_host && !used_prefetch;
        if (need_stage) {
            a.stage_k = tmp_;
            a.stage_v = mlp_;
            a.stage_bytes = stage_bytes_;
            if (first && wb_) {
                // The first split card may hold a tap sum in tmp_. Only it can borrow wb_.
                a.stage_k = wb_;
                a.stage_bytes = std::min(stage_bytes_, (size_t) E * E * sizeof(*wb_));
            }
            if (first || (!m.cut().split() && !stage_host && !s.window)) {
                // The packed down input (or w16_ on native cuBLAS) is idle until the feed-forward step.
                if (native_cublas) {
                    a.stage_state = w16_;
                    a.stage_state_bytes = w16_elems_ * sizeof(uint16_t);
                } else {
                    a.stage_state = mx8 ? mxh_ : a4d_;
                    a.stage_state_bytes = mx8 ? mx::act_bytes(kChunk, F) : fp4d::act_bytes(kChunk, F);
                }
            }
        }
        if (g.hierarchical && !s.window)
            zha::attend(m.hierarchy()[l], {pos, a.q, s.n_head, 1.f, a.out, nullptr, nullptr, nullptr,
                                           a.gate, a.ld_gate}, rows, st);
        else
            attn_prompt(a, rows, st);
        if (used_prefetch) start_prefetch(next_global(l + 1));
        if (mx8) {
            mx::quantize_tokens(att_, rows, qd, qd, mxa_, st);
            mx::Product p = one(w.o, mxa_);
            p.dst = tmp_, p.ld_dst = E;
            mx::run(p, st);
        } else if (native_cublas) {
            if (use_fp8_) {
                const int n_pad = std::min(prompt_chunk(g), (rows + 15) & ~15);
                f32_to_fp8_dynamic(att_, act8_, reinterpret_cast<uint32_t*>(fp8_scales_), fp8_scales_ + 1, (int64_t) rows * qd, st);
                if (n_pad > rows) cudaMemsetAsync(act8_ + (size_t) rows * qd, 0, (size_t) (n_pad - rows) * qd, st);
                mul_native_fp8_slice(w.o, 0, E, act8_, att_, tmp_, E, rows, st);
            } else if (use_i8_) {
                auto* a8 = reinterpret_cast<int8_t*>(act8_);
                i8p::quantize_group(att_, i8p::In::F32, rows, qd, qd, i8_group_, a8, i8_act_scales_, st);
                mul_native_i8_slice(w.o, 0, E, a8, i8_act_scales_, att_, tmp_, E, rows, st);
            } else {
                const int n_pad = std::min(prompt_chunk(g), (rows + 7) & ~7);
                f32_to_f16_clamped(att_, act16_, (int64_t) rows * qd, st);
                if (n_pad > rows) cudaMemsetAsync(act16_ + (size_t) rows * qd, 0, (size_t) (n_pad - rows) * qd * sizeof(uint16_t), st);
                mul_native_slice(w.o, 0, E, act16_, att_, tmp_, E, rows, st);
            }
        } else if (native_mmq) {
            mul(w.o, att_, tmp_, E);
        } else if (w.stq_o.blob) {
            stq_prompt_gemm(dense_of(w.stq_o), att_, false, tmp_, E, rows, stq_, st);
        } else {
            fp4d::quantize(att_, rows, qd, qd, a4_, gs_, st);
            fp4d::product(w.o.w, w.o.scale, E, qd, a4_, gs_, rows, tmp_, E, false, st);
        }
        add_norm(x_, tmp_, w.post_attn, g.post_eps, rows, E, st);
        // A streamed FFN (one the placement policy left whole in mapped RAM, read in decode from the staging buffer) is
        // read here straight from its mapped pointer: the prompt path is compute-bound, so only the decode path streams.
        if (native_cublas) {
            bk::rms_norm_rows(x_, w.ffn_norm, tmp_, rows, E, g.rms_eps, st);
            if (use_fp8_) {
                const int n_pad = std::min(prompt_chunk(g), (rows + 15) & ~15);
                uint32_t* d_amax = reinterpret_cast<uint32_t*>(fp8_scales_);
                f32_to_fp8_dynamic(tmp_, act8_, d_amax, fp8_scales_ + 1, (int64_t) rows * E, st);
                if (n_pad > rows) cudaMemsetAsync(act8_ + (size_t) rows * E, 0, (size_t) (n_pad - rows) * E, st);
                // d_amax is no longer read after f32_to_fp8_dynamic; cublasLt reads fp8_scales_[1] (d_scale_a).
                cudaMemsetAsync(d_amax, 0, sizeof(uint32_t), st);
                for (int64_t f0 = 0; f0 < F; f0 += gu_strip_) {
                    const int64_t sn = std::min(gu_strip_, F - f0);
                    mul_native_fp8_slice(w.gate, f0, sn, act8_, tmp_, strip_g_, sn, rows, st);
                    mul_native_fp8_slice(w.up, f0, sn, act8_, tmp_, strip_u_, sn, rows, st);
                    swiglu_strip_to_f16(strip_g_, strip_u_, hidden16_, rows, (int) sn, (int) F, (int) f0, st, d_amax);
                }
                f16_to_fp8_by_amax(hidden16_, hidden8_, d_amax, fp8_scales_ + 1, (int64_t) rows * F, st);
                if (n_pad > rows) cudaMemsetAsync(hidden8_ + (size_t) rows * F, 0, (size_t) (n_pad - rows) * F, st);
                mul_native_fp8_slice(w.down, 0, E, hidden8_, nullptr, mlp_, E, rows, st);
            } else if (use_i8_) {
                auto* a8 = reinterpret_cast<int8_t*>(act8_);
                i8p::quantize_group(tmp_, i8p::In::F32, rows, E, E, i8_group_, a8, i8_act_scales_, st);
                for (int64_t f0 = 0; f0 < F; f0 += gu_strip_) {
                    const int64_t sn = std::min(gu_strip_, F - f0);
                    mul_native_i8_slice(w.gate, f0, sn, a8, i8_act_scales_, tmp_, strip_g_, sn, rows, st);
                    mul_native_i8_slice(w.up, f0, sn, a8, i8_act_scales_, tmp_, strip_u_, sn, rows, st);
                    swiglu_strip_to_f16(strip_g_, strip_u_, hidden16_, rows, (int) sn, (int) F, (int) f0, st);
                }
                auto* h8 = reinterpret_cast<int8_t*>(hidden8_);
                i8p::quantize_group(hidden16_, i8p::In::F16, rows, F, F, i8_group_, h8, i8_act_scales_, st);
                mul_native_i8_slice(w.down, 0, E, h8, i8_act_scales_, nullptr, mlp_, E, rows, st, hidden16_);
            } else {
                const int n_pad = std::min(prompt_chunk(g), (rows + 7) & ~7);
                f32_to_f16_clamped(tmp_, act16_, (int64_t) rows * E, st);
                if (n_pad > rows) cudaMemsetAsync(act16_ + (size_t) rows * E, 0, (size_t) (n_pad - rows) * E * sizeof(uint16_t), st);
                for (int64_t f0 = 0; f0 < F; f0 += gu_strip_) {
                    const int64_t sn = std::min(gu_strip_, F - f0);
                    mul_native_slice(w.gate, f0, sn, act16_, tmp_, strip_g_, sn, rows, st);
                    mul_native_slice(w.up, f0, sn, act16_, tmp_, strip_u_, sn, rows, st);
                    swiglu_strip_to_f16(strip_g_, strip_u_, hidden16_, rows, (int) sn, (int) F, (int) f0, st);
                }
                if (n_pad > rows) cudaMemsetAsync(hidden16_ + (size_t) rows * F, 0, (size_t) (n_pad - rows) * F * sizeof(uint16_t), st);
                mul_native_slice(w.down, 0, E, hidden16_, nullptr, mlp_, E, rows, st);
            }
        } else if (native_mmq) {
            bk::rms_norm_rows(x_, w.ffn_norm, tmp_, rows, E, g.rms_eps, st);
            mul(w.gate, tmp_, gate_, F);
            mul(w.up, tmp_, up_, F);
            bk::swiglu_scaled(gate_, up_, nullptr, nullptr, hidden_, rows, F, F, st);
            mul(w.down, hidden_, mlp_, E);
        } else if (mx8) {   // the SwiGLU of gate and up fused into their product, its fp16 rows rounded again for down
            stq_rms_norm_f32(x_, w.ffn_norm, g.rms_eps, rows, E, tmp_, st);
            mx::quantize_tokens(tmp_, rows, E, E, mxa_, st);
            mx::Product gu = one(w.gate_up, mxa_);
            gu.dst_f16 = h16_, gu.ld_dst = F, gu.swiglu = true;
            mx::run(gu, st);
            mx::quantize_f16(h16_, rows, F, F, mxh_, st);
            mx::Product dn = one(w.down, mxh_);
            dn.dst = mlp_, dn.ld_dst = E;
            mx::run(dn, st);
        } else if (w.stq_gate.blob && w.stq_up.blob && w.stq_down.blob) {
            stq_prompt_norm_mlp(dense_of(w.stq_gate), dense_of(w.stq_up), dense_of(w.stq_down), x_, w.ffn_norm,
                                g.rms_eps, mlp_, E, rows, stq_, st);
        } else if (!w.stq_gate.blob && !w.stq_up.blob && !w.stq_down.blob) {
            fp4d::rms_norm_quantize_static(x_, w.ffn_norm, g.rms_eps, rows, E, w.in_gate_up, a4_, gs_, st);
            fp4d::swiglu_quantize_static(w.gate.w, w.up.w, w.gate.scale, w.up.scale, F, E, a4_, gs_, rows, w.in_down, a4d_, gsd_, st);
            fp4d::product(w.down.w, w.down.scale, E, F, a4d_, gsd_, rows, mlp_, E, false, st);
        } else {
            throw std::runtime_error("museglimmer prompt: mixed STQ and NVFP4 within one layer's MLP is not supported");
        }
        FfnEnd fe;
        fe.x = x_, fe.mlp = mlp_, fe.n_post = w.post_ffw, fe.eps_post = g.post_eps, fe.eps = g.rms_eps;
        const bool next_stq = (l + 1 < g.n_layers) && (mx8 || m.layer(l + 1).stq_qgkv.blob != nullptr);
        if (next_stq) fe.next_w = m.layer(l + 1).attn_norm, fe.xn = tmp_;
        ffn_end(fe, rows, E, st);
        if (l + 1 < g.n_layers && !next_stq) attn_input(l + 1);
        for (int j = 0; j < kTaps; ++j)
            if (kTapLayers[j] == l) drafter_tap(j, x_, rows, st);
        if (paced && (l % kSlice == kSlice - 1 || l + 1 == l1)) cudaEventRecord(pace_[(l / kSlice) % 2], st);
    }
}

}  // namespace basalt::models::museglimmer
