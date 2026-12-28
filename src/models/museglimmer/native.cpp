// Native GGUF projections share the engine's Q8_1 activation and matrix-vector / MMQ tensor-core paths.
#include "models/museglimmer/model.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/native_mmvq.hpp"

#include <cstdlib>

namespace basalt::models::museglimmer {
namespace bk = basalt::kernels;
namespace mmq = basalt::prefill::mmq;

void embedding_rows(const Mat& m, const int32_t* ids, int rows, float eps, float* out, cudaStream_t st, bool norm) {
    if (!m.native()) return embed_rows(m.w, m.scale, m.rows, ids, rows, (int) m.K, eps, out, st, norm);
    bk::iq_embed_rows(m.type, m.w, bk::iq_row_bytes(m.type, m.K), ids, rows, m.K, out, st);
    if (norm) bk::rms_norm_weighted(out, nullptr, rows, m.K, eps, st);
}

namespace {
int mmq_min_rows() {
    static const int v = [] {
        if (const char* e = std::getenv("BASALT_DECODE_MMQ_MIN")) return std::atoi(e);
        return 4;
    }();
    return v;
}

bool use_mmq(const Mat& m, int rows, const NativeMmq* dm) {
    return dm && dm->ctx && rows >= mmq_min_rows() && rows <= dm->max_rows &&
           m.type != 30 && mmq::fits(m.type, m.rows);
}

void mmq_run(const Mat& m, const void* xq, float* y, int rows, const NativeMmq& dm, cudaStream_t st) {
    mmq::Product p;
    p.w = m.w;
    p.type = m.type;
    p.w_rows = m.rows;
    p.w_cols = m.K;
    p.expert_bytes = mmq::matrix_bytes(m.type, m.rows, m.K);
    p.n = 1;
    p.xq = xq;
    p.bounds = dm.bounds + 2 * rows;
    p.ids = dm.ids;
    p.total_rows = p.max_rows = rows;
    p.dst = y;
    p.ld_dst = m.rows;
    dm.ctx->run(p, st);
    if (m.gguf_scale != 1.0f) bk::scale_inplace(y, m.rows * rows, m.gguf_scale, st);
}

const void* pack(const void* act, int64_t K, int rows, void* q, cudaStream_t st) {
    bf16_to_q8_1_rows(static_cast<const uint16_t*>(act), rows, K, q, st);
    return q;
}

void product(const Mat& m, const void* q, float* y, int rows, cudaStream_t st) {
    if (bk::native_mmvq_supported(m.type))
        bk::native_mmvq(m.type, m.w, q, y, (int) m.K, (int) m.rows, rows, st);
    else
        bk::iq_mmvq(m.type, m.w, q, y, (int) m.K, (int) m.rows, rows, st);
    if (m.gguf_scale != 1.0f) bk::scale_inplace(y, m.rows * rows, m.gguf_scale, st);
}

void run_group(const Mat* const* mats, float* const* ys, int count, const void* act, int rows,
               const bk::wgemm::Workspace& ws, cudaStream_t st, const NativeMmq* dm) {
    bool any_mmq = false;
    for (int i = 0; i < count; ++i) any_mmq |= use_mmq(*mats[i], rows, dm);
    if (!any_mmq) {
        const void* xq = pack(act, mats[0]->K, rows, ws.partial, st);
        for (int i = 0; i < count; ++i) product(*mats[i], xq, ys[i], rows, st);
        return;
    }
    const int64_t K = mats[0]->K;
    bk::to_f32(static_cast<const uint16_t*>(act), ws.partial, K * rows, st);
    int last_mmq_type = -1;
    const void* xq_vec = nullptr;
    for (int i = 0; i < count; ++i) {
        const Mat& m = *mats[i];
        if (use_mmq(m, rows, dm)) {
            if (m.type != last_mmq_type) {
                mmq::quantize(ws.partial, nullptr, dm->q8, m.type, K, K, rows, st);
                last_mmq_type = m.type;
            }
            mmq_run(m, dm->q8, ys[i], rows, *dm, st);
        } else {
            if (!xq_vec) xq_vec = pack(act, K, rows, ws.partial + K * rows, st);
            product(m, xq_vec, ys[i], rows, st);
        }
    }
}
}  // namespace

void native_product(const Mat& m, const void* act, float* y, int rows, const bk::wgemm::Workspace& ws, cudaStream_t st,
                    const NativeMmq* dm) {
    if (use_mmq(m, rows, dm)) {
        bk::to_f32(static_cast<const uint16_t*>(act), ws.partial, m.K * rows, st);
        mmq::quantize(ws.partial, nullptr, dm->q8, m.type, m.K, m.K, rows, st);
        mmq_run(m, dm->q8, y, rows, *dm, st);
        return;
    }
    product(m, pack(act, m.K, rows, ws.partial, st), y, rows, st);
}

void native_qkvg(const Mat& q, const Mat& ag, const Mat& k, const Mat& v, const void* act,
                 float* yq, float* yg, float* yk, float* yv, int rows, const bk::wgemm::Workspace& ws, cudaStream_t st,
                 const NativeMmq* dm) {
    const Mat* mats[4] = {&q, &ag, &k, &v};
    float* ys[4] = {yq, yg, yk, yv};
    run_group(mats, ys, 4, act, rows, ws, st, dm);
}

void native_qkv(const Mat& q, const Mat& k, const Mat& v, const void* act,
                float* yq, float* yk, float* yv, int rows, const bk::wgemm::Workspace& ws, cudaStream_t st,
                const NativeMmq* dm) {
    const Mat* mats[3] = {&q, &k, &v};
    float* ys[3] = {yq, yk, yv};
    run_group(mats, ys, 3, act, rows, ws, st, dm);
}

void native_kv(const Mat& k, const Mat& v, const void* act,
               float* yk, float* yv, int rows, const bk::wgemm::Workspace& ws, cudaStream_t st,
               const NativeMmq* dm) {
    const Mat* mats[2] = {&k, &v};
    float* ys[2] = {yk, yv};
    run_group(mats, ys, 2, act, rows, ws, st, dm);
}

void native_swiglu(const Mat& gate, const Mat& up, const void* act, void* bf16, float* y, int rows,
                   const bk::wgemm::Workspace& ws, cudaStream_t st, const NativeMmq* dm) {
    float* g = ws.partial;
    float* u = g + gate.rows * rows;
    if (use_mmq(gate, rows, dm) && use_mmq(up, rows, dm)) {
        float* xf = u + gate.rows * rows;
        bk::to_f32(static_cast<const uint16_t*>(act), xf, gate.K * rows, st);
        mmq::quantize(xf, nullptr, dm->q8, gate.type, gate.K, gate.K, rows, st);
        mmq_run(gate, dm->q8, g, rows, *dm, st);
        if (up.type != gate.type) mmq::quantize(xf, nullptr, dm->q8, up.type, up.K, up.K, rows, st);
        mmq_run(up, dm->q8, u, rows, *dm, st);
    } else {
        const void* q = pack(act, gate.K, rows, u + gate.rows * rows, st);
        product(gate, q, g, rows, st);
        product(up, q, u, rows, st);
    }
    if (bf16) bk::swiglu_bf16(g, u, bf16, rows, gate.rows, gate.rows, st);
    else bk::swiglu_scaled(g, u, nullptr, nullptr, y, rows, gate.rows, gate.rows, st);
}

void native_mlp(const Mat& gate, const Mat& up, const Mat& down, const void* act, float* y, int rows,
                const bk::wgemm::Workspace& ws, cudaStream_t st, const NativeMmq* dm) {
    float* g = ws.partial;
    float* u = g + gate.rows * rows;
    if (use_mmq(gate, rows, dm) && use_mmq(up, rows, dm) && use_mmq(down, rows, dm)) {
        float* xf = u + gate.rows * rows;
        bk::to_f32(static_cast<const uint16_t*>(act), xf, gate.K * rows, st);
        mmq::quantize(xf, nullptr, dm->q8, gate.type, gate.K, gate.K, rows, st);
        mmq_run(gate, dm->q8, g, rows, *dm, st);
        if (up.type != gate.type) mmq::quantize(xf, nullptr, dm->q8, up.type, up.K, up.K, rows, st);
        mmq_run(up, dm->q8, u, rows, *dm, st);
        mmq::swiglu_clamped_quantize(g, u, dm->q8, down.type, rows, gate.rows, 0.0f, st, nullptr, /*exact_exp=*/true);
        mmq_run(down, dm->q8, y, rows, *dm, st);
        return;
    }
    void* q = u + gate.rows * rows;
    pack(act, gate.K, rows, q, st);
    product(gate, q, g, rows, st);
    product(up, q, u, rows, st);
    swiglu_to_q8_1_rows(g, u, rows, gate.rows, q, st);
    product(down, q, y, rows, st);
}
}  // namespace basalt::models::museglimmer
