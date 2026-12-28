// src/models/museglimmer/model.hpp - a loaded Muse Glimmer pack: every weight on the main card as the release stores it
// (NVFP4 planes: the attention's stacked [q; gate; k; v] and output projections, the MLP, the token embedding and the
// head), the norms as fp32 factors made from their BF16 weights at load. An 8-bit pack holds the same matrices as MXFP8
// blocks (Pack::mx8), the MLP's gate and up stacked.
#pragma once
#include "basalt/kernels/zha.hpp"

#include "basalt/core/pooled_kv.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/model/memory_plan.hpp"
#include "basalt/kernels/window_gemm.hpp"
#include "basalt/model/batch_driver.hpp"
#include "basalt/model/split_hooks.hpp"
#include "basalt/models/museglimmer/kernels.hpp"
#include "basalt/models/museglimmer/stq_dense.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "models/museglimmer/pack.hpp"
#include "models/museglimmer/split.hpp"
#include "models/museglimmer/vision/encoder.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <vector>

namespace basalt::models::museglimmer {

constexpr int64_t kDefaultContext = 8192;
/// Rows of a prompt chunk (prompt.hpp): a window layer's ring holds its window and a chunk.
constexpr int kChunk = 2048;
inline int native_prompt_chunk() {
    static const int c = [] {
        if (const char* env = std::getenv("BASALT_NATIVE_CHUNK")) {
            const int v = std::atoi(env);
            if (v >= 256 && v <= kChunk && v % 256 == 0) return v;
        }
        return 1024;
    }();
    return c;
}
enum class NativePrefillMode : uint8_t { Fp8 = 0, Fp16 = 1 };
inline NativePrefillMode native_prefill_mode() {
    static const NativePrefillMode m = [] {
        if (const char* env = std::getenv("BASALT_NATIVE_PREFILL")) {
            if (std::strcmp(env, "fp16") == 0) return NativePrefillMode::Fp16;
        }
        return NativePrefillMode::Fp8;
    }();
    return m;
}
inline int prompt_chunk(const Geometry& g) { return g.native ? (g.hierarchical ? 256 : native_prompt_chunk()) : kChunk; }

/// A lone DFlash session on an NVFP4 pack can use a full batch of target rows to check a greedy lookup proposal.
/// The neural block and the attention scratch keep their own widths.
constexpr int kLookupRows = kBatchRows;
constexpr int kTreeNodes = 32;   ///< a draft tree's nodes at most (kernels::DraftTree)
inline int verify_rows(const Pack& pack, const model::LoadRequest& req, bool split) {
    if (pack.geo.native && req.sessions <= 1 && req.draft && req.spec > kRows && pack.geo.draft.block == kRows && !split)
        return std::min(req.spec, kTreeNodes);
    const bool nvfp4 = !pack.has_stq && !pack.mx8 && !pack.geo.native;   // an STQ, 8-bit or GGUF pack keeps the block width
    return req.sessions <= 1 && req.draft && req.spec == kRows && pack.geo.draft.block == kRows && nvfp4 && !split
               ? kLookupRows : kRows;
}
/// The layers whose residual outputs the DFlash 2 drafter reads (its target_layer_ids), tap j after layer kTapLayers[j].
constexpr int kTaps = 5;
constexpr int kTapLayers[kTaps] = {1, 13, 25, 37, 49};

/// An NVFP4 matrix [rows][K] in planes (kernels/nvfp4_planes.hpp) and its device FP32 tensor scale; in an 8-bit pack an
/// MXFP8 matrix (type 46 blocks, a row's K / 128 blocks of 132 bytes) with no tensor scale; or in native GGUF blocks.
struct Mat {
    const uint8_t* w = nullptr;
    const float* scale = nullptr;
    int64_t rows = 0, K = 0;
    int type = 45;
    float gguf_scale = 1.0f;  // GGUF NVFP4 per-matrix multiplier, in addition to block scales
    bool native() const { return type != 45; }
};

/// A fixed address for each cached projection, including across replays of captured graphs.
struct VisionCopy {
    Mat* mat;
    const void* host;
    uint64_t bytes, offset = 0;
};

/// A streamed FFN: a layer whose whole FFN (gate, up, down) the placement policy keeps in mapped RAM. A decode window
/// copies the three matrices into the staging buffer before the layer's MLP and reads the copies.
struct StreamedFfn {
    int layer = 0;
    uint64_t off[3] = {};      ///< gate, up, down: their byte offsets in the staging buffer (256 B aligned)
    uint64_t bytes[3] = {};    ///< their bytes
    const void* host[3] = {};  ///< their mapped host pointers (gate, up, down)
    const Mat* mat[3] = {};    ///< the layer's Mat (never mutated: the kernels get stack copies)
};

/// The layers whose whole FFN the interleaved policy streams: `m` layers spread over [first, n_layers), skipping the
/// DFlash tap layers, at least `min_gap` apart while m <= `max_small`. Empty when m layers cannot be placed.
std::vector<int> ffn_spread_layers(int n_layers, int m, int first = 8, int min_gap = 12, int max_small = 4);
/// The device bytes of the FFN staging buffer: the largest whole FFN (gate, up, down), 256 B aligned, page rounded.
uint64_t ffn_staging_bytes(const Pack& pack);
/// The policy's answer for a spill of `shortfall` bytes past the embedding: the smallest M whose spaced whole FFNs cover it
/// within `room` bytes of mapped budget (m 0, no layers: nothing fits, or no M keeps the minimum gap).
struct FfnStreamPlan {
    int m = 0;
    std::vector<int> layers;
    uint64_t bytes = 0;   ///< their page-rounded bytes (what the card gives back)
};
FfnStreamPlan plan_ffn_stream(const Pack& pack, uint64_t shortfall, uint64_t room);
/// Whether the interleaved FFN policy is paid for at this spill: a spill the leftover cache cannot absorb (bigger than the
/// staging buffer) that the projection weights themselves cause, not the vision workspace, which the card had already
/// given up before the placement.
bool ffn_stream_worth(uint64_t spill, uint64_t stage, uint64_t vision_extra);
/// What place_native did: the mapped bytes it pinned, the streamed layers it placed whole, and the staging bytes it
/// reserved out of `need` to pay for their copies (0: no spill, nothing streamed).
struct NativePlacement {
    uint64_t pinned = 0;
    uint64_t staging = 0;
    std::vector<int> streamed_layers;
};
/// Test hook: plan the starts that follow without the interleaved FFN stream, so a test can compare one start's output
/// against the streamed placement's. It is not a setting: no flag or config entry reaches it.
void ffn_stream_off_for_test(bool off);
/// Test hook: what the interleaved FFN policy makes of the start `req` would take from `pack` on a card with `free`
/// bytes free and `host_available` bytes of RAM, with no side effects. The general forward test uses it to establish that
/// its fixture is a qualifying spill before it asserts that the stream is active.
NativePlacement place_native_for_test(const Pack& pack, const model::LoadRequest& req, uint64_t free,
                                      uint64_t host_available);

/// Small reusable MMQ (IMMA int8 tensor core) workspace for native GGUF multi-row decode / DFlash2 verify & draft.
struct NativeMmq {
    prefill::mmq::Context* ctx = nullptr;
    void* q8 = nullptr;
    const int32_t* ids = nullptr;
    const int32_t* bounds = nullptr;   // pairs {0, r} for r in 0..max_rows
    int max_rows = 0;
};

void embedding_rows(const Mat& m, const int32_t* ids, int rows, float eps, float* out, cudaStream_t st, bool norm = true);
void native_product(const Mat& m, const void* act, float* y, int rows, const kernels::wgemm::Workspace& ws, cudaStream_t st,
                    const NativeMmq* mmq = nullptr);
void native_qkvg(const Mat& q, const Mat& ag, const Mat& k, const Mat& v, const void* act,
                 float* yq, float* yg, float* yk, float* yv, int rows, const kernels::wgemm::Workspace& ws, cudaStream_t st,
                 const NativeMmq* mmq = nullptr);
void native_qkv(const Mat& q, const Mat& k, const Mat& v, const void* act,
                float* yq, float* yk, float* yv, int rows, const kernels::wgemm::Workspace& ws, cudaStream_t st,
                const NativeMmq* mmq = nullptr);
void native_kv(const Mat& k, const Mat& v, const void* act,
               float* yk, float* yv, int rows, const kernels::wgemm::Workspace& ws, cudaStream_t st,
               const NativeMmq* mmq = nullptr);
void native_swiglu(const Mat& gate, const Mat& up, const void* act, void* bf16, float* y, int rows,
                   const kernels::wgemm::Workspace& ws, cudaStream_t st, const NativeMmq* mmq = nullptr);
void native_mlp(const Mat& gate, const Mat& up, const Mat& down, const void* act, float* y, int rows,
                const kernels::wgemm::Workspace& ws, cudaStream_t st, const NativeMmq* mmq = nullptr);

struct LayerWeights {
    LayerShape sh;
    RopeTab rope;                         ///< the layer kind's rotary tables (a global layer's rotate nothing)
    /// the norms' factors: 1 + w of the release's centered BF16 weights, in fp32 (on a split attn_norm sits on the card
    /// of the layer before, whose ffn_end applies it)
    const float *attn_norm = nullptr, *post_attn = nullptr, *ffn_norm = nullptr, *post_ffw = nullptr;
    Mat q, attn_gate, k, v;               ///< separate projections in a native pack
    Mat qgkv, o, gate, up, down;          ///< qgkv: rows q [n_head hd], gate [n_head hd], k [n_kv hd], v [n_kv hd]
    Mat gate_up;                          ///< an 8-bit pack's MLP input matrices as one: gate's n_ff rows, then up's
    StqMat stq_qgkv, stq_o, stq_gate, stq_up, stq_down;   ///< non-null blob when that projection is STQ_PAIR1
    /// the release's static activation scales of the MLP (device fp32 scalars), for the prompt path's W4A4 MLP: gate's
    /// (the release gives up the same one) and down's
    const float *in_gate_up = nullptr, *in_down = nullptr;
};

inline StqDenseMat dense_of(const StqMat& m) { return {m.trellis(), m.suh(), m.svh(), m.rows, m.K, m.rate_n}; }

/// One device slab holds a layer's five NVFP4 projection matrices at 4 KiB offsets, avoiding per-matrix 2 MiB rounding.
struct LayerSlab {
    uint64_t off_qgkv = 0, off_o = 0, off_gate = 0, off_up = 0, off_down = 0, slab_bytes = 0;
};

LayerSlab make_layer_slab(const Geometry& g);
bool layer_nvfp4_packable(const Pack& pack, int l);
/// Each layer's device weight bytes after slab packing, shared by single-card planning and split accounting.
std::vector<uint64_t> packed_layer_weight_bytes(const Pack& pack);
/// Total device weight bytes for a single-card load before any host embedding mapping.
uint64_t packed_card_weight_bytes(const Pack& pack, const model::LoadRequest& req, int64_t want);

/// Shared single-card weight and embedding placement decision for both dry planning and live loading.
struct SingleCardPlacement {
    uint64_t gpu_weights = 0;       ///< packed weights placed on the card
    uint64_t host_embedding = 0;    ///< mapped pinned host bytes for token_embd (0 when on card)
    uint64_t workspace = 0;         ///< shared_bytes(...)
    uint64_t reserve = 0;           ///< VRAM reserve + vision_room(...)
    uint64_t conv = 0;              ///< kSessionOwn + conv_bytes(...)
    bool map_embd_host = false;     ///< true when token_embd is placed in mapped pinned host RAM
};

/// Pure single-card embedding placement decision from precomputed byte budgets (no CUDA calls; CPU-testable).
/// `host_pinnable`: known page-locked host RAM budget in bytes, or nullopt when unknown.
SingleCardPlacement decide_single_card_placement(const Pack& pack, uint64_t packed_weights, uint64_t workspace,
                                                 uint64_t reserve, uint64_t conv, uint64_t free_vram,
                                                 bool vram_known, std::optional<uint64_t> host_pinnable);

SingleCardPlacement plan_single_card_placement(const Pack& pack, const model::LoadRequest& req, int64_t want, KvType kv,
                                               uint64_t free_vram, bool vram_known, std::optional<uint64_t> host_pinnable,
                                               uint64_t adapter_bytes = 0);

/// plan_single_card_placement for `--kv-resident auto`: every cell in VRAM, less what the check after it counts past that.
SingleCardPlacement plan_auto_placement(const Pack& pack, const model::LoadRequest& req, int64_t want, KvType kv, uint64_t free_vram,
                                        bool vram_known, std::optional<uint64_t> host_pinnable, uint64_t adapter_bytes);
/// One conversation's device caches and fixed region at `context` positions.
uint64_t conv_bytes(const Geometry& g, int64_t context, KvType kv, bool drafter, int rows, bool kv_host_vmm = false);
/// Whether an optional second staging buffer (counted in `need`) leaves room for the rest of the requested KV pool.
bool staging_fits(uint64_t need, uint64_t free_b, const core::KvFloorPlan& plan, int64_t floor);
int global_layers(const Geometry& g);
/// Whether the prompt path's staging planes hold two decode staging slots at `context` positions.
bool prompt_aliases_two(const Geometry& g, int64_t context, KvType kv);
/// Places the mapped projections in the vision workspace at `prompt` bytes in. With `whole_ffn` a layer's whole FFN
/// (gate, up, down) is one unit: all three are placed when all three fit in the room left, else all three stay mapped.
/// Returns the bytes placed.
uint64_t place_vision_copies(std::vector<VisionCopy>& copies, uint64_t prompt, uint64_t region,
                             const std::vector<LayerWeights>& layers, bool whole_ffn);

/// The dry run of a start (memory_plan.hpp), from the pack's tensor table.
void plan_memory(const model::MemoryAsk& ask, model::MemoryPlan& p);

/// What a start allocates after `--kv-resident auto` has measured the free memory and decided, and no plan counts: the
/// prompt path's cuBLAS handle, kernel modules, stream resources (about 120 MiB seen). attach() cannot spill any more, so
/// auto leaves this free.
inline constexpr uint64_t kAutoUncounted = 192ull << 20;

/// Whether `--kv-resident auto` keeps every global layer in VRAM on one card: what `--kv-resident 0` starts with fits
/// `free_b`, the card's free bytes beside its weights (no CUDA calls; CPU-testable). As there, several slots share the
/// pool: one conversation of the whole context must fit (its window graphs counted), and the KV floor asked for.
/// `dev`: the floor shape with every cell in VRAM; `workspace`, `reserve`, `conv`: SingleCardPlacement's for that layout.
bool device_kv_fits(const core::KvFloorShape& dev, int64_t kv_floor, uint64_t workspace, uint64_t reserve, uint64_t conv,
                    uint64_t free_b);

/// Holds the KV floor (--kv-pool) beside one conversation of `one_conv` bytes, then selects how many global layers stay in
/// VRAM once `--kv-resident auto` spills (device_kv_fits is false), with the exact `kv_floor_shape` helper, and recomputes
/// `floor_shape`/`floor_shapes`/`floor_extra` for the chosen mixed layout. `err`: why the start refuses, for plan() and for
/// --gpu-plan alike; empty: it does not. `spare`: least_spare, part of `one_conv`.
int assign_host_vmm_layers(const Pack& pack, int64_t want, KvType kv, bool has_drafter, int verify_rows,
                           uint64_t gran, int n_sess, uint64_t free_b, uint64_t one_conv, uint64_t spare, int64_t kv_floor,
                           bool kv_host_vmm, bool kv_host_vmm_auto, std::vector<uint8_t>& host_vmm_layer,
                           core::KvFloorShape& floor_shape, std::vector<core::KvFloorShape>& floor_shapes,
                           uint64_t& floor_extra, std::string& err);

class PromptPath;
struct DraftWeights;

class MuseGlimmerModel final : public model::LoadedModel, public model::SplitHooks {
public:
    MuseGlimmerModel();
    ~MuseGlimmerModel() override;
    model::Result plan(const model::LoadRequest& req, core::LoadPlan& reads,
                       std::vector<std::unique_ptr<model::ModelSession>>& sessions) override;
    model::Result attach(const model::LoadRequest& req, std::vector<std::unique_ptr<model::ModelSession>>& sessions) override;
    const model::ModelDesc& desc() const override { return desc_; }
    int64_t context() const override { return ctx_; }
    std::string gpu_report(int card) const override { return card < 0 ? std::string() : split_report((size_t) card); }

    const Pack& pack() const { return pack_; }
    zha::Cache& hierarchy() const { return hierarchy_; }
    const Geometry& geo() const { return pack_.geo; }
    const LayerWeights& layer(int l) const { return layers_[(size_t) l]; }
    const Mat& embedding() const { return embd_; }            ///< [vocab_rows][n_embd], NVFP4 or MXFP8 (Pack::mx8)
    const Mat& head() const { return head_; }                 ///< [vocab_rows][n_embd], the same
    const float* output_norm() const { return output_norm_; }
    KvType kv_type() const { return kv_; }
    bool kv_host_vmm() const { return kv_host_vmm_; }
    bool layer_host_vmm(int l) const {
        return kv_host_vmm_ && l >= 0 && (size_t) l < host_vmm_layer_.size() && host_vmm_layer_[(size_t) l];
    }
    int host_vmm_layers() const;
    int kv_stage_slots() const { return kv_stage_slots_; }
    bool kv_alias_prompt() const { return kv_alias_prompt_; }
    /// The format layer `l`'s cells take (kernels.hpp layer_kv: --kv nvfp4 keeps the window layers fp16).
    KvType layer_kv_type(int l) const { return layer_kv(kv_, pack_.geo.swa[(size_t) l]); }
    int device() const { return device_; }
    int sessions() const { return flags_.sessions > 0 ? flags_.sessions : 1; }
    const model::LoadRequest& flags() const { return flags_; }
    /// The pack holds a drafter (its dflash.* tensors) and it is loaded (drafter.hpp; --spec 2 or more).
    bool has_drafter() const { return draft_ != nullptr; }
    const DraftWeights& drafter() const { return *draft_; }
    /// What the sessions share (session_internal.hpp's Shared): made by the first, gone with the last.
    std::weak_ptr<void>& shared() { return shared_; }
    /// Each layer's projection bytes on the card (the server's weight map).
    const std::vector<uint64_t>& layer_bytes() const { return layer_bytes_; }
    uint64_t weight_bytes() const { return weight_bytes_; }             ///< the card's weight bytes (the load log's figure)
    uint64_t host_embedding_bytes() const { return host_embedding_bytes_; } ///< mapped pinned host bytes for token_embd (0 on card)
    /// The streamed FFNs: whole FFNs the placement policy kept in mapped RAM, copied into the staging buffer before
    /// their layer's MLP.
    const std::vector<StreamedFfn>& ffn_stream() const { return ffn_stream_; }
    const std::vector<int>& ffn_stream_layers() const { return ffn_stream_layers_; }   ///< the policy's layers
    const StreamedFfn* streamed_ffn(int l) const;
    int streamed_index(int l) const;        ///< index of layer l in the streamed list, -1 when it is not streamed
    bool has_ffn_stream() const { return !ffn_stream_.empty() && ffn_stage_ != nullptr; }
    uint8_t* ffn_stage() const { return ffn_stage_; }
    uint64_t ffn_stage_bytes() const { return ffn_stage_total_; }
    /// The prefetch of streamed FFN `index` on `st`: the copy stream waits for `st`'s work so far and for the FFN that
    /// last held the slot, copies the layer's three matrices into it and records `copy_done`. No wait on `st`: the
    /// compute stream runs on through the resident layers while the copy runs; only the consumer (ffn_consume, before
    /// the streamed layer's gate/up) waits for it.
    void ffn_prefetch(int index, cudaStream_t st) const;
    void ffn_consume(int index, cudaStream_t st) const;   ///< `st` waits for the copy of `index` (the consumer's wait)
    void ffn_release(int index, cudaStream_t st) const;   ///< the compute of `index` is done: its slot is free again
    int verify_rows() const { return museglimmer::verify_rows(pack_, flags_, cut_.split()); }
    int window_rows() const { return std::max(verify_rows(), museglimmer::window_rows(sessions())); }
    /// [split] Where the layers run (split.hpp): one card unless gpu-mode split.
    const CardCut& cut() const { return cut_; }
    int card_of(int l) const { return cut_.card_of(l); }
    int device_of(int card) const { return cut_.device_of(card); }
    /// Card `card`'s KV pool: the cells of its layers (and on the main card the sessions' fixed regions).
    core::SharedKvPool& kv_pool(int card = 0) { return *pools_[(size_t) card]; }
    const core::SharedKvPool& kv_pool(int card = 0) const { return *pools_[(size_t) card]; }
    /// New pool pages of card `card` are cleared here (the greatest priority).
    cudaStream_t clear_stream(int card = 0) const { return clear_streams_[(size_t) card]; }
    /// What a running session takes from the pool at least (set by each session made).
    void set_least(uint64_t bytes) { least_ = bytes; }
    /// [vision] The image encoder (staged with --vision, else empty) and the card's spare its region's room is lent beside.
    vision::ImageEncoder& encoder() const { return vis_; }
    uint64_t card_spare() const { return card_spare_; }
    uint8_t* shared_region() const { return shared_region_; }
    uint64_t shared_prompt_bytes() const { return shared_prompt_bytes_; }
    bool restore_projections() const;
    uint64_t pool_spare(int card = 0) const {
        return card >= 0 && (size_t) card < pool_spares_.size() ? pool_spares_[(size_t) card] : card_spare_;
    }
    /// The global layers' bytes of one position (on card `card`; -1: every card).
    uint64_t position_bytes(int card = -1) const;
    /// Same, counted on host NUMA VMM when `--kv-resident host` backs the global layers (0 otherwise).
    uint64_t host_position_bytes(int card = -1) const;

private:
    float* norm(const std::string& name, bool centered, std::string& err);
    bool mat(const std::string& name, int64_t rows, int64_t K, core::LoadPlan& reads, int file, Mat& m, std::string& err);
    bool proj_mat(const std::string& name, int64_t rows, int64_t K, core::LoadPlan& reads, int file, Mat& nv, StqMat& stq, std::string& err);
    bool mx8_mat(const std::string& name, int64_t rows, int64_t K, core::LoadPlan& reads, int file, Mat& m, std::string& err);
    bool mat_host_mapped(const std::string& name, int64_t rows, int64_t K, core::LoadPlan& reads, int file, Mat& m, std::string& err);
    bool mat_into_dev(const std::string& name, int64_t rows, int64_t K, core::LoadPlan& reads, int file, void* dev_dst, Mat& m,
                      std::string& err);
    float* small_f32(const std::string& name, core::LoadPlan& reads, int file, std::string& err);
    // drafter_load.cpp
    bool load_drafter(core::LoadPlan& reads, int file, std::string& err);
    float* f32_of_bf16(const std::string& name, int64_t n, std::string& err);
    const uint16_t* bf16_as_stored(const std::string& name, int64_t rows, int64_t cols, core::LoadPlan& reads, int file, std::string& err,
                                   bool host_mapped = false);
    void* device_buf(uint64_t bytes);
    void release_dev_from(size_t mark);
    uint64_t pool_room(int card = 0) const;   ///< the device memory card `card`'s pool may take now
    // [split] split.cpp: the hooks (model/split_hooks.hpp), each card's fit at the context and its pool's budget
    model::SplitSpec split_spec(const model::GpuCards& c) const override;
    bool split_place(const model::SplitCut& cut, const std::vector<int>& devices, std::string& err) override;
    std::string split_part(size_t card) const override;
    model::Result split_fit(int64_t want, uint64_t vision_extra, uint64_t vision_modules);
    model::Result split_pools();
    std::vector<uint64_t> split_free_;      ///< each card's free bytes before the load
    int64_t split_want_ = 0;
    uint64_t split_vision_ = 0;

    mutable zha::Cache hierarchy_;
    Pack pack_;
    model::ModelDesc desc_;
    model::LoadRequest flags_;
    std::vector<LayerWeights> layers_;
    std::set<std::string> mapped_;
    std::vector<void*> pinned_;
    std::vector<VisionCopy> mapped_copies_, vision_copies_;
    uint8_t* shared_region_ = nullptr;   // prompt scratch followed by projection copies, reused for pictures
    uint64_t shared_prompt_bytes_ = 0;   // prefix reserved for PromptPath inside shared_region_
    std::vector<std::pair<int, void*>> dev_; ///< every device allocation and its device, freed with the model
    void* embd_host_ = nullptr;              ///< mapped pinned host memory for token_embd when single-card free memory is tight
    uint64_t host_embedding_bytes_ = 0;
    int load_dev_ = 0;                       ///< the device mat()/norm()/device_buf() allocate on (the layer's card)
    Mat embd_, head_;
    std::unique_ptr<DraftWeights> draft_;
    float* output_norm_ = nullptr;
    std::vector<RopeTab> rope_swa_;          ///< per card
    RopeTab rope_full_;
    uint64_t weight_bytes_ = 0;
    std::vector<uint64_t> layer_bytes_;
    KvType kv_ = KvType::F16;
    bool kv_host_vmm_ = false;
    std::vector<uint8_t> host_vmm_layer_;                      // per layer: 1 if global layer is backed in host NUMA VMM
    int kv_stage_slots_ = 0;                 ///< dedicated Shared kv_k/v staging slots (0 when aliased to PromptPath)
    bool kv_alias_prompt_ = false;           ///< alone(): decode staging reuses PromptPath::tmp_/mlp_ (0 extra VRAM)
    int device_ = 0, fd_ = -1;
    int64_t ctx_ = kDefaultContext;
    std::weak_ptr<void> shared_;
    int64_t kv_floor_ = 0;
    CardCut cut_;
    std::vector<std::unique_ptr<core::SharedKvPool>> pools_;   // per card
    std::vector<cudaStream_t> clear_streams_;                  // per card
    std::vector<uint64_t> pool_spares_;                        // per card: what its pool leaves free
    uint64_t least_ = 0;
    std::vector<uint64_t> floor_extras_;     ///< per card: what the KV floor adds beside one conversation
    core::KvFloorShape floor_shape_;
    std::vector<core::KvFloorShape> floor_shapes_;   ///< per card: its cells' share of a conversation
    mutable vision::ImageEncoder vis_;       ///< [vision]
    uint64_t card_spare_ = 0;
    std::vector<int> ffn_stream_layers_;     ///< the placement policy's streamed layers
    std::vector<StreamedFfn> ffn_stream_;    ///< their copies into the staging buffer (attach)
    uint8_t* ffn_stage_ = nullptr;           ///< one whole FFN of staging room, 256 B aligned regions (attach)
    uint64_t ffn_stage_total_ = 0;           ///< the staging buffer's bytes `need` paid for (0: nothing streamed)
    cudaStream_t ffn_copy_stream_ = nullptr;
    std::vector<cudaEvent_t> ffn_copy_done_, ffn_compute_done_, ffn_fork_;   // per streamed FFN
};

/// The embedding's rows of `tokens` (device) into `out` [rows][n_embd], normed without a weight unless `norm` is false
/// (the drafter's anchor and mask rows): embed_rows, or embed_rows_mx8 over an 8-bit pack's table.
inline void embed_tokens(const MuseGlimmerModel& m, const int32_t* tokens, int rows, float* out, void* stream, bool norm = true) {
    const Geometry& g = m.geo();
    const Mat& em = m.embedding();
    if (em.native()) embedding_rows(em, tokens, rows, g.rms_eps, out, static_cast<cudaStream_t>(stream), norm);
    else if (m.pack().mx8) embed_rows_mx8(em.w, tokens, rows, g.n_embd, g.rms_eps, out, stream, norm);
    else embed_rows(em.w, em.scale, em.rows, tokens, rows, g.n_embd, g.rms_eps, out, stream, norm);
}

/// Single source of truth for PromptPath's device scratch bytes (matching PromptPath::unpark and attach_bytes).
uint64_t prompt_path_bytes(const Pack& pack, int64_t context, KvType kv, int sessions, bool drafter, bool kv_host_vmm,
                           bool split = false);

/// [vision] The device bytes a request's pictures take beyond the prompt path's buffers they borrow (0 without --vision or
/// with a pack without the tower).
uint64_t vision_room(const Pack& pack, bool vision, bool drafter, int64_t stage_cells = 0, KvType kv = KvType::F16,
                     int sessions = 1, bool split = false);

/// A session over `model`; null with `err` set.
std::unique_ptr<model::ModelSession> make_session(MuseGlimmerModel& model, std::string& err);

/// What a session keeps beside the pool on the main card (the sampling buffers and staging).
constexpr uint64_t kSessionOwn = 16ull << 20;
/// The device bytes a running slot's window graphs take, counted in the pool beside its pages.
constexpr uint64_t kSessionGraphs = 48ull << 20;
uint64_t conversation_budget(const Pack& pack, int64_t context, KvType kv, int sessions, bool drafter, uint64_t gran,
                             bool kv_host_vmm = false);
/// The device bytes every session shares once on the card: the forward's scratch and the prompt path's.
uint64_t shared_bytes(const Geometry& g, int64_t context, KvType kv, int sessions, bool drafter, bool has_stq = false,
                      bool mx8 = false, int rows = kRows, bool kv_host_vmm = false, int kv_stage_slots = -1);
/// A window layer's ring: the window and a chunk, rounded up to whole tiles of the prompt attention's keys (32 and 48), so
/// a tile's cells never wrap.
inline int64_t ring_cells(const Geometry& g) { return ((int64_t) g.window + prompt_chunk(g) + 95) / 96 * 96; }
/// Stage cells sized for PromptPath::tmp_/mlp_ when host-VMM is active (on native GGUF, cap at 147,456 cells = 72 MiB/plane,
/// which fits 2-slot NVFP4 decode ping-pong at 256K and saves 112 MiB VRAM; INT8 bumps up via host_vmm_alias_bytes).
inline int64_t host_vmm_stage_cells(const Geometry& g, int64_t context) {
    return g.native ? std::min<int64_t>(context, 147456) : context;
}
/// A cell of a window layer (`window`) or a global one under --kv `kv`.
inline uint64_t cell_bytes(const Geometry& g, KvType kv, bool window) {
    if (g.hierarchical && !window) return zha::summary_step(g.n_kv);
    return (uint64_t) kv_cell_bytes(layer_kv(kv, window), g.n_kv, g.hd);
}
/// The prompt path's two prefetch planes (prompt.cpp's kv_k_ and kv_v_): the keys and the values of one spilled global layer
/// over `cells` positions. It makes them only while they leave kPrefetchKeep (or the card's spare, if larger) free, and
/// otherwise reads the host cells directly, which is slower.
inline constexpr uint64_t kPrefetchKeep = 256ull << 20;
inline uint64_t prefetch_bytes(const Geometry& g, KvType kv, int64_t cells) { return 2 * cell_bytes(g, kv, false) * (uint64_t) cells; }
/// What that takes free beside the card's spare: the planes, and as much of kPrefetchKeep as `spare` does not already hold.
inline uint64_t prefetch_room(const Geometry& g, KvType kv, int64_t cells, uint64_t spare) {
    return prefetch_bytes(g, kv, cells) + (spare < kPrefetchKeep ? kPrefetchKeep - spare : 0);
}
/// The least the card's spare is once `asked` bytes are to stay free, known before an image encoder is staged: its kernels take
/// at most half of them (plan() holds them to it), and `room` (vision_room) comes on top. plan() and --gpu-plan size the
/// layers they keep with it, so that both keep the same ones.
inline uint64_t least_spare(uint64_t asked, bool vision, uint64_t room) { return asked - (vision ? asked / 2 : 0) + room; }
/// Minimum per-plane PromptPath staging bytes to alias 2-slot host-VMM ping-pong (bumps `int8` from 512 to 544 B/token).
inline size_t host_vmm_alias_bytes(const Geometry& g, int64_t context, KvType kv) {
    if (kv != KvType::I8 || context <= 0) return 0;
    const size_t cell_b = (size_t) kv_cell_bytes(kv, g.n_kv, g.hd);
    const size_t stride = (((size_t) context * cell_b) + 255) & ~(size_t) 255;
    return stride + (size_t) context * cell_b;
}
/// A session's per-position caches as it lays them side by side (core::PooledKv::add_cells), each one's bytes a position:
/// the global layers' K and V in `full` (over the context), the window layers' in `ring` (over `ring_cap` positions,
/// ring_cells). Layers [l0, l1) (l1 -1: to the last), the cells a card of a split holds.
void pool_cells(const Geometry& g, KvType kv, std::vector<uint64_t>& full, std::vector<uint64_t>& ring, int64_t& ring_cap,
                int l0 = 0, int l1 = -1);
/// The device bytes the start's attach allocates for `sessions` slots beside the pool: the forward's scratch and the
/// prompt path's buffers the first session makes, and every session's own buffers.
uint64_t attach_bytes(const Pack& pack, int64_t context, KvType kv, int sessions, bool drafter, int rows = kRows,
                      bool kv_host_vmm = false, int kv_stage_slots = -1);
/// A session's fixed region of the pool, mapped while it holds a conversation: its logits and the head's padded rows, then
/// with the drafter (`drafter`) its rings (pool_draft_rings).
uint64_t pool_fixed_bytes(const Geometry& g, bool drafter, int rows = kRows);
/// The drafter's rings in a fixed region at `at` (its bytes past the logits): layer l's keys at [2 l], values at [2 l + 1].
void pool_draft_rings(const Geometry& g, int rows, uint8_t* at, std::vector<uint16_t*>& dk, std::vector<uint16_t*>& dv);
/// The KV floor (--kv-pool full|N, core::KvFloorShape) from the pack and the flags alone.
/// Layers [l0, l1) only, and the fixed region only on the `main` card: a card of a split.
core::KvFloorShape kv_floor_shape(const Pack& pack, KvType kv, int64_t context, int sessions, bool drafter, int rows, uint64_t gran,
                                  int l0 = 0, int l1 = -1, bool main = true, bool kv_host_vmm = false,
                                  int resident_globals = -1);
/// [split] A later card's device bytes beside its layers and pool: its forward scratch (no head) and its prompt path's
/// buffers (session.cpp).
uint64_t later_card_bytes(const Geometry& g, int sessions, bool drafter, bool has_stq = false, bool mx8 = false,
                          int64_t stage_cells = 0, size_t kv_stage_bytes = 0, int kv_stage_slots = 2);
/// The drafter's weights on the main card when it runs: its BF16 vectors as fp32, the rest as stored (model.cpp).
uint64_t drafter_card_bytes(const Pack& pack);
/// The split-K workspace of the decode window's products (floats of partial sums, tickets): the text model's NVFP4
/// products (an 8-bit pack's, `mx8`, take none) and the drafter's.
void window_workspace(const Geometry& g, size_t& partial, size_t& tickets, bool mx8 = false);

}  // namespace basalt::models::museglimmer
