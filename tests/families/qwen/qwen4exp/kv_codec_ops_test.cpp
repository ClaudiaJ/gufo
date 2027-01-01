#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <gufo/ext/experimental/kv_codec.hpp>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/families/qwen/qwen4exp_engine/continuation_layout.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/kernels.hpp"
#include "src/families/qwen/qwen4exp_model/config.hpp"
#include "src/families/qwen/qwen4exp_model/rope_scaling.hpp"

namespace q = gufo::models::qwen4exp::rocm;
namespace qfn = gufo::models::qwen4exp;
namespace kc = gufo::quant::kv_codec;

namespace {

constexpr std::uint32_t kKvHeads = 2;
constexpr std::uint32_t kDim = 256;
constexpr std::uint32_t kRotary = 64;
constexpr std::uint32_t kRatio = 4;
constexpr std::uint32_t kKvWidth = kKvHeads * kDim;
constexpr float kTheta = 1e7F;
constexpr float kEps = 1e-6F;

void Require(bool cond, const std::string& msg) {
  if (!cond)
    throw std::runtime_error(msg);
}

void CheckHip(hipError_t err, const char* op) {
  if (err != hipSuccess)
    throw std::runtime_error(std::string(op) + ": " + hipGetErrorString(err));
}

template<typename T>
class HipBuf {
public:
  explicit HipBuf(std::size_t n) : n_(n) {
    if (n_ == 0)
      return;
    void* p = nullptr;
    CheckHip(hipMalloc(&p, bytes()), "hipMalloc");
    CheckHip(hipMemset(p, 0, bytes()), "hipMemset");
    ptr_ = static_cast<T*>(p);
  }
  ~HipBuf() {
    if (ptr_ != nullptr)
      (void)hipFree(ptr_);
  }
  HipBuf(const HipBuf&) = delete;
  HipBuf& operator=(const HipBuf&) = delete;
  [[nodiscard]] T* get() noexcept { return ptr_; }
  [[nodiscard]] std::size_t bytes() const noexcept { return n_ * sizeof(T); }

private:
  T* ptr_{nullptr};
  std::size_t n_{0};
};

template<typename T>
void Upload(HipBuf<T>* dst, const std::vector<T>& src) {
  Require(dst->bytes() == src.size() * sizeof(T), "upload size mismatch");
  CheckHip(
      hipMemcpy(dst->get(), src.data(), dst->bytes(), hipMemcpyHostToDevice),
      "hipMemcpy H2D");
}

template<typename T>
std::vector<T> Download(HipBuf<T>* src, std::size_t count) {
  std::vector<T> out(count);
  CheckHip(hipMemcpy(out.data(), src->get(), count * sizeof(T),
                     hipMemcpyDeviceToHost),
           "hipMemcpy D2H");
  return out;
}

std::vector<float> MakeValues(std::size_t count, std::uint32_t seed,
                              float scale) {
  std::vector<float> out(count);
  std::uint32_t s = seed;
  for (std::size_t i = 0; i < count; ++i) {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    out[i] = scale * static_cast<float>(static_cast<int>(s & 0xFFFFU) - 32768) /
             32768.0F;
  }
  return out;
}

std::vector<std::uint8_t> EncodeRowsHost(const std::vector<float>& src,
                                         std::uint32_t rows,
                                         std::uint32_t row_dim,
                                         kc::RowCodec codec) {
  const std::size_t stride = qfn::KvRowBytes(row_dim, codec);
  std::vector<std::uint8_t> out(std::size_t{rows} * stride, 0);
  for (std::uint32_t r = 0; r < rows; ++r) {
    kc::EncodeRow(
        std::span<const float>(src.data() + std::size_t{r} * row_dim, row_dim),
        codec,
        std::as_writable_bytes(std::span<std::uint8_t>(
            out.data() + std::size_t{r} * stride, stride)));
  }
  return out;
}

std::vector<float> DecodeRowsHost(const std::vector<std::uint8_t>& src,
                                  std::uint32_t rows, std::uint32_t row_dim,
                                  kc::RowCodec codec) {
  const std::size_t stride = qfn::KvRowBytes(row_dim, codec);
  std::vector<float> out(std::size_t{rows} * row_dim, 0.0F);
  for (std::uint32_t r = 0; r < rows; ++r) {
    kc::DecodeRow(
        std::as_bytes(std::span<const std::uint8_t>(
            src.data() + std::size_t{r} * stride, stride)),
        codec,
        std::span<float>(out.data() + std::size_t{r} * row_dim, row_dim));
  }
  return out;
}

void CheckStoreKv(kc::RowCodec codec) {
  constexpr std::uint32_t n = 17;
  constexpr std::uint32_t start = 5;
  const std::size_t row_bytes = qfn::KvRowBytes(kKvWidth, codec);
  const auto src = MakeValues(std::size_t{n} * kKvWidth, 0x1010U, 2.5F);
  const auto want = EncodeRowsHost(src, n, kKvWidth, codec);

  HipBuf<float> d_src(src.size());
  HipBuf<std::uint8_t> d_cache(std::size_t{start + n} * row_bytes);
  HipBuf<std::uint32_t> d_pos(1);
  Upload(&d_src, src);
  Upload(&d_pos, std::vector<std::uint32_t>{start});

  q::StoreKv(d_src.get(), d_cache.get(), n, kKvWidth, d_pos.get(), nullptr,
             codec);
  CheckHip(hipDeviceSynchronize(), "StoreKv sync");

  const auto got_all = Download(&d_cache, std::size_t{start + n} * row_bytes);
  std::size_t mismatches = 0;
  for (std::size_t i = 0; i < want.size(); ++i) {
    if (got_all[std::size_t{start} * row_bytes + i] != want[i])
      ++mismatches;
  }
  Require(mismatches == 0,
          "StoreKv byte mismatch count=" + std::to_string(mismatches));
}

void CheckPrepareAndBatch(kc::RowCodec k_codec, kc::RowCodec v_codec,
                          std::uint32_t heads, bool prefill) {
  constexpr std::uint32_t n = 9;
  constexpr std::uint32_t start = 12;
  const std::uint32_t stride = 2 * heads * kDim + 2 * kKvWidth;
  const auto packed = MakeValues(std::size_t{n} * stride, 0x2020U, 1.5F);
  const auto q_gamma = MakeValues(kDim, 0x2021U, 1.0F);
  const auto k_gamma = MakeValues(kDim, 0x2022U, 1.0F);

  const std::size_t k_rb = qfn::KvRowBytes(kKvWidth, k_codec);
  const std::size_t v_rb = qfn::KvRowBytes(kKvWidth, v_codec);
  const std::size_t f16_rb = qfn::KvRowBytes(kKvWidth, kc::RowCodec::kF16);

  HipBuf<float> d_packed(packed.size());
  HipBuf<float> d_qg(q_gamma.size()), d_kg(k_gamma.size());
  HipBuf<float> d_q(std::size_t{n} * heads * kDim);
  HipBuf<float> d_gate(std::size_t{n} * heads * kDim);
  HipBuf<std::uint8_t> d_k(std::size_t{start + n} * k_rb);
  HipBuf<std::uint8_t> d_v(std::size_t{start + n} * v_rb);
  HipBuf<std::uint8_t> d_k_ref(std::size_t{start + n} * f16_rb);
  HipBuf<std::uint8_t> d_v_ref(std::size_t{start + n} * f16_rb);
  HipBuf<std::uint32_t> d_pos(1);
  Upload(&d_packed, packed);
  Upload(&d_qg, q_gamma);
  Upload(&d_kg, k_gamma);
  Upload(&d_pos, std::vector<std::uint32_t>{start});

  // Run F16 reference PrepareAttention to get exact normalized+rotated K/V
  // (up to F16) and also compare PrepareAttention against direct F32 -> Encode
  // via StoreKv on the same prepared values? Better: verify V exact bytes
  // directly from packed V, and verify K decoded values match F16
  // PrepareAttention within quantization tolerance!
  Require(q::PrepareAttention(d_packed.get(), stride, d_qg.get(), d_kg.get(),
                              d_q.get(), d_gate.get(), d_k.get(), d_v.get(), n,
                              heads, kKvHeads, kDim, kRotary, d_pos.get(),
                              kTheta, kEps, nullptr, nullptr, prefill, {}, {},
                              k_codec, v_codec),
          "PrepareAttention returned false");
  Require(q::PrepareAttention(
              d_packed.get(), stride, d_qg.get(), d_kg.get(), d_q.get(),
              d_gate.get(), d_k_ref.get(), d_v_ref.get(), n, heads, kKvHeads,
              kDim, kRotary, d_pos.get(), kTheta, kEps, nullptr, nullptr,
              prefill, {}, {}, kc::RowCodec::kF16, kc::RowCodec::kF16),
          "PrepareAttention F16 ref returned false");
  CheckHip(hipDeviceSynchronize(), "PrepareAttention sync");

  // V is stored raw without norm/rope, so bytes must be 100% identical to host
  // EncodeRow.
  std::vector<float> v_src(std::size_t{n} * kKvWidth);
  for (std::uint32_t t = 0; t < n; ++t) {
    const float* row =
        packed.data() + std::size_t{t} * stride + 2 * heads * kDim + kKvWidth;
    std::memcpy(v_src.data() + std::size_t{t} * kKvWidth, row,
                kKvWidth * sizeof(float));
  }
  const auto want_v = EncodeRowsHost(v_src, n, kKvWidth, v_codec);
  const auto got_v = Download(&d_v, std::size_t{start + n} * v_rb);
  std::size_t v_mismatches = 0;
  for (std::size_t i = 0; i < want_v.size(); ++i) {
    if (got_v[std::size_t{start} * v_rb + i] != want_v[i])
      ++v_mismatches;
  }
  Require(v_mismatches == 0, "PrepareAttention V byte mismatch count=" +
                                 std::to_string(v_mismatches));

  // K is RMSNorm + RoPE + EncodeRow; verify decoded K matches F16 K within
  // quant bound.
  const auto got_k_bytes = Download(&d_k, std::size_t{start + n} * k_rb);
  const auto ref_k_bytes = Download(&d_k_ref, std::size_t{start + n} * f16_rb);
  std::vector<std::uint8_t> got_k_slice(
      got_k_bytes.begin() + std::ptrdiff_t(start * k_rb), got_k_bytes.end());
  std::vector<std::uint8_t> ref_k_slice(
      ref_k_bytes.begin() + std::ptrdiff_t(start * f16_rb), ref_k_bytes.end());
  const auto got_k = DecodeRowsHost(got_k_slice, n, kKvWidth, k_codec);
  const auto ref_k =
      DecodeRowsHost(ref_k_slice, n, kKvWidth, kc::RowCodec::kF16);
  double max_k_err = 0.0;
  for (std::size_t i = 0; i < got_k.size(); ++i) {
    max_k_err = std::max(max_k_err,
                         std::fabs(static_cast<double>(got_k[i] - ref_k[i])));
  }
  const double k_bound = k_codec == kc::RowCodec::kF16    ? 1e-6
                         : k_codec == kc::RowCodec::kQ8_0 ? 3e-2
                                                          : 3e-1;
  Require(max_k_err < k_bound, "PrepareAttention K decoded error too large: " +
                                   std::to_string(max_k_err));

  // PrepareAttentionBatch: 2 sessions, 3 + 2 rows -> verify exact byte match vs
  // single PrepareAttention.
  if (!prefill) {
    constexpr std::uint32_t s0_pos = 12;
    constexpr std::uint32_t s1_pos = 15;
    HipBuf<std::uint8_t> b_k0(std::size_t{s0_pos + 3} * k_rb);
    HipBuf<std::uint8_t> b_v0(std::size_t{s0_pos + 3} * v_rb);
    HipBuf<std::uint8_t> b_k1(std::size_t{s1_pos + 2} * k_rb);
    HipBuf<std::uint8_t> b_v1(std::size_t{s1_pos + 2} * v_rb);
    HipBuf<std::uint32_t> d_pos0(1), d_pos1(1);
    Upload(&d_pos0, std::vector<std::uint32_t>{s0_pos});
    Upload(&d_pos1, std::vector<std::uint32_t>{s1_pos});

    std::vector<q::AttentionBatchRow> rows_h = {
        {d_pos0.get(), 0, 0}, {d_pos0.get(), 1, 0}, {d_pos0.get(), 2, 0},
        {d_pos1.get(), 0, 1}, {d_pos1.get(), 1, 1},
    };
    std::vector<q::AttentionBatchSession> sess_h = {
        {b_k0.get(), b_v0.get(), nullptr, nullptr, d_pos0.get(), nullptr, 3, 0},
        {b_k1.get(), b_v1.get(), nullptr, nullptr, d_pos1.get(), nullptr, 2, 0},
    };
    HipBuf<q::AttentionBatchRow> d_rows(rows_h.size());
    HipBuf<q::AttentionBatchSession> d_sess(sess_h.size());
    Upload(&d_rows, rows_h);
    Upload(&d_sess, sess_h);

    q::AttentionBatchTable table{d_rows.get(), d_sess.get()};
    Require(q::PrepareAttentionBatch(d_packed.get(), stride, d_qg.get(),
                                     d_kg.get(), d_q.get(), d_gate.get(), 5,
                                     heads, kKvHeads, kDim, kRotary, kTheta,
                                     kEps, table, nullptr, k_codec, v_codec),
            "PrepareAttentionBatch returned false");
    CheckHip(hipDeviceSynchronize(), "PrepareAttentionBatch sync");

    const auto got_bk0 = Download(&b_k0, std::size_t{s0_pos + 3} * k_rb);
    const auto got_bv0 = Download(&b_v0, std::size_t{s0_pos + 3} * v_rb);
    const auto got_bk1 = Download(&b_k1, std::size_t{s1_pos + 2} * k_rb);
    const auto got_bv1 = Download(&b_v1, std::size_t{s1_pos + 2} * v_rb);
    for (std::size_t i = 0; i < 3 * k_rb; ++i) {
      Require(got_bk0[s0_pos * k_rb + i] == got_k_bytes[start * k_rb + i],
              "PrepareAttentionBatch session 0 K byte mismatch");
    }
    for (std::size_t i = 0; i < 3 * v_rb; ++i) {
      Require(got_bv0[s0_pos * v_rb + i] == got_v[start * v_rb + i],
              "PrepareAttentionBatch session 0 V byte mismatch");
    }
    // Session 1 used packed[3..4] at positions 15..16 == start + 3..4!
    for (std::size_t i = 0; i < 2 * k_rb; ++i) {
      Require(got_bk1[s1_pos * k_rb + i] == got_k_bytes[(start + 3) * k_rb + i],
              "PrepareAttentionBatch session 1 K byte mismatch");
    }
    for (std::size_t i = 0; i < 2 * v_rb; ++i) {
      Require(got_bv1[s1_pos * v_rb + i] == got_v[(start + 3) * v_rb + i],
              "PrepareAttentionBatch session 1 V byte mismatch");
    }
  }
}

void CheckRerotateQuant(kc::RowCodec codec) {
  constexpr std::uint32_t rows = 16;
  const std::size_t rb = qfn::KvRowBytes(kKvWidth, codec);
  const auto src = MakeValues(std::size_t{rows} * kKvWidth, 0x3030U, 1.0F);
  const qfn::YarnRope from{};
  qfn::RopeScaling rs{};
  rs.factor = 1.5625F;
  rs.original_context = 262144;
  rs.beta_fast = 32.0F;
  rs.beta_slow = 1.0F;
  const qfn::YarnRope to = qfn::MakeYarnRope(rs, kRotary, kTheta);

  HipBuf<float> d_src(src.size()), d_work(src.size());
  HipBuf<std::uint8_t> d_from(std::size_t{rows} * rb);
  HipBuf<std::uint8_t> d_want(std::size_t{rows} * rb);
  HipBuf<std::uint32_t> d_pos(1);
  Upload(&d_src, src);
  Upload(&d_pos, std::vector<std::uint32_t>{0});

  CheckHip(hipMemcpy(d_work.get(), d_src.get(), d_src.bytes(),
                     hipMemcpyDeviceToDevice),
           "d2d");
  q::Rope(d_work.get(), rows, kKvHeads, kDim, kRotary, d_pos.get(), kTheta,
          nullptr, nullptr, from);
  q::StoreKv(d_work.get(), d_from.get(), rows, kKvWidth, d_pos.get(), nullptr,
             codec);

  CheckHip(hipMemcpy(d_work.get(), d_src.get(), d_src.bytes(),
                     hipMemcpyDeviceToDevice),
           "d2d");
  q::Rope(d_work.get(), rows, kKvHeads, kDim, kRotary, d_pos.get(), kTheta,
          nullptr, nullptr, to);
  q::StoreKv(d_work.get(), d_want.get(), rows, kKvWidth, d_pos.get(), nullptr,
             codec);

  q::RerotateKeys(d_from.get(), d_from.get(), 0, rows, kKvHeads, kDim, kRotary,
                  1, kTheta, nullptr, from, to, nullptr, codec);
  CheckHip(hipDeviceSynchronize(), "RerotateKeys sync");

  const auto got_bytes = Download(&d_from, std::size_t{rows} * rb);
  const auto want_bytes = Download(&d_want, std::size_t{rows} * rb);

  // Also test out-of-place RerotateKeys (source != destination) to verify
  // non-rotary quantized blocks are copied byte-identically.
  HipBuf<std::uint8_t> d_out_of_place(std::size_t{rows} * rb);
  CheckHip(hipMemset(d_out_of_place.get(), 0xA5, d_out_of_place.bytes()),
           "memset oop");
  q::RerotateKeys(d_want.get(), d_out_of_place.get(), 0, rows, kKvHeads, kDim,
                  kRotary, 1, kTheta, nullptr, to, from, nullptr, codec);
  CheckHip(hipDeviceSynchronize(), "RerotateKeys oop sync");
  const auto oop_bytes = Download(&d_out_of_place, std::size_t{rows} * rb);

  // Non-rotary blocks (dims 64..255 => blocks 2..7 per head) must be
  // bit-identical!
  const std::size_t blk_bytes = qfn::KvRowBytes(kc::kBlockElements, codec);
  const std::size_t head_bytes = qfn::KvRowBytes(kDim, codec);
  for (std::uint32_t r = 0; r < rows; ++r) {
    for (std::uint32_t h = 0; h < kKvHeads; ++h) {
      const std::size_t base =
          std::size_t{r} * rb + std::size_t{h} * head_bytes;
      for (std::size_t off = 2 * blk_bytes; off < head_bytes; ++off) {
        Require(got_bytes[base + off] == want_bytes[base + off],
                "RerotateKeys modified non-rotary quantized block");
        Require(oop_bytes[base + off] == want_bytes[base + off],
                "RerotateKeys out-of-place did not copy non-rotary block");
      }
    }
  }

  const auto got = DecodeRowsHost(got_bytes, rows, kKvWidth, codec);
  const auto want = DecodeRowsHost(want_bytes, rows, kKvWidth, codec);
  double max_err = 0.0;
  for (std::size_t i = 0; i < got.size(); ++i) {
    max_err =
        std::max(max_err, std::fabs(static_cast<double>(got[i] - want[i])));
  }
  const double bound = codec == kc::RowCodec::kF16    ? 5e-3
                       : codec == kc::RowCodec::kQ8_0 ? 3e-2
                                                      : 3e-1;
  Require(max_err < bound,
          "RerotateKeys decoded error too large: " + std::to_string(max_err));
}

std::vector<float> CpuAttentionRef(
    const std::vector<float>& q_vec, const std::vector<float>& gate_vec,
    const std::vector<float>& k_dec, const std::vector<float>& v_dec,
    const std::vector<std::uint32_t>& mask, std::uint32_t mask_words,
    std::uint32_t n_tokens, std::uint32_t start_pos, std::uint32_t heads,
    bool apply_gate) {
  std::vector<float> out(std::size_t{n_tokens} * heads * kDim, 0.0F);
  const double scale = 1.0 / std::sqrt(static_cast<double>(kDim));
  const std::uint32_t group = heads / kKvHeads;
  for (std::uint32_t t = 0; t < n_tokens; ++t) {
    const std::uint32_t pos = start_pos + t;
    const std::uint32_t n_kv = pos + 1;
    const std::uint32_t complete_blocks = n_kv / kRatio;
    const std::uint32_t tail_begin = complete_blocks * kRatio;
    for (std::uint32_t h = 0; h < heads; ++h) {
      const std::uint32_t kvh = h / group;
      const float* qp = q_vec.data() + (std::size_t{t} * heads + h) * kDim;
      std::vector<std::uint32_t> visible;
      if (mask.empty()) {
        visible.resize(pos + 1);
        for (std::uint32_t p = 0; p <= pos; ++p)
          visible[p] = p;
      } else {
        for (std::uint32_t b = 0; b < complete_blocks; ++b) {
          const std::uint32_t w = b >> 5;
          if (w < mask_words &&
              ((mask[std::size_t{t} * mask_words + w] >> (b & 31)) & 1U) != 0) {
            for (std::uint32_t p = b * kRatio; p < (b + 1) * kRatio; ++p)
              visible.push_back(p);
          }
        }
        for (std::uint32_t p = tail_begin; p <= pos; ++p)
          visible.push_back(p);
      }
      double m = -std::numeric_limits<double>::infinity();
      std::vector<double> scores(visible.size());
      for (std::size_t idx = 0; idx < visible.size(); ++idx) {
        const float* kp =
            k_dec.data() + (std::size_t{visible[idx]} * kKvHeads + kvh) * kDim;
        double dot = 0.0;
        for (std::uint32_t d = 0; d < kDim; ++d)
          dot += static_cast<double>(qp[d]) * static_cast<double>(kp[d]);
        scores[idx] = dot * scale;
        m = std::max(m, scores[idx]);
      }
      double sum = 0.0;
      std::vector<double> acc(kDim, 0.0);
      for (std::size_t idx = 0; idx < visible.size(); ++idx) {
        const double w = std::exp(scores[idx] - m);
        sum += w;
        const float* vp =
            v_dec.data() + (std::size_t{visible[idx]} * kKvHeads + kvh) * kDim;
        for (std::uint32_t d = 0; d < kDim; ++d)
          acc[d] += w * static_cast<double>(vp[d]);
      }
      float* op = out.data() + (std::size_t{t} * heads + h) * kDim;
      const float* gp =
          apply_gate ? gate_vec.data() + (std::size_t{t} * heads + h) * kDim
                     : nullptr;
      for (std::uint32_t d = 0; d < kDim; ++d) {
        double val = acc[d] / sum;
        if (gp != nullptr) {
          const double sig =
              1.0 / (1.0 + std::exp(-static_cast<double>(gp[d])));
          val *= sig;
        }
        op[d] = static_cast<float>(val);
      }
    }
  }
  return out;
}

void CheckAttentionParity(kc::RowCodec k_codec, kc::RowCodec v_codec,
                          std::uint32_t heads, std::uint32_t n_tokens,
                          std::uint32_t start_pos, bool sparse) {
  const std::uint32_t total_kv = start_pos + n_tokens;
  const auto q_h =
      MakeValues(std::size_t{n_tokens} * heads * kDim, 0x4001U, 0.5F);
  const auto g_h =
      MakeValues(std::size_t{n_tokens} * heads * kDim, 0x4002U, 1.0F);
  const auto k_f32 =
      MakeValues(std::size_t{total_kv} * kKvWidth, 0x4003U, 0.6F);
  const auto v_f32 =
      MakeValues(std::size_t{total_kv} * kKvWidth, 0x4004U, 0.8F);

  const auto k_enc = EncodeRowsHost(k_f32, total_kv, kKvWidth, k_codec);
  const auto v_enc = EncodeRowsHost(v_f32, total_kv, kKvWidth, v_codec);
  const auto k_dec = DecodeRowsHost(k_enc, total_kv, kKvWidth, k_codec);
  const auto v_dec = DecodeRowsHost(v_enc, total_kv, kKvWidth, v_codec);

  std::vector<std::uint32_t> mask;
  std::uint32_t mask_words = 0;
  std::uint32_t list_cap = 0;
  if (sparse) {
    const std::uint32_t max_blocks = (total_kv + kRatio - 1) / kRatio;
    mask_words = (max_blocks + 31) / 32;
    list_cap = max_blocks;
    mask.assign(std::size_t{n_tokens} * mask_words, 0U);
    for (std::uint32_t t = 0; t < n_tokens; ++t) {
      const std::uint32_t cb = (start_pos + t + 1) / kRatio;
      for (std::uint32_t b = 0; b < cb; ++b) {
        if (((b + t) % 3) != 0)
          mask[std::size_t{t} * mask_words + (b >> 5)] |= (1U << (b & 31));
      }
    }
  }

  HipBuf<float> d_q(q_h.size()), d_g(g_h.size());
  HipBuf<std::uint8_t> d_k(k_enc.size()), d_v(v_enc.size());
  HipBuf<std::uint32_t> d_pos(1);
  HipBuf<std::uint32_t> d_mask(mask.empty() ? 1 : mask.size());
  HipBuf<std::uint32_t> d_lists(
      std::max<std::size_t>(1, std::size_t{n_tokens} * list_cap));
  HipBuf<std::uint32_t> d_counts(n_tokens);
  HipBuf<float> d_out(q_h.size());
  constexpr std::uint32_t kSplits = 4;
  HipBuf<float> d_partials(std::size_t{n_tokens} * heads * kSplits *
                           (kDim + 2));

  Upload(&d_q, q_h);
  Upload(&d_g, g_h);
  Upload(&d_k, k_enc);
  Upload(&d_v, v_enc);
  Upload(&d_pos, std::vector<std::uint32_t>{start_pos});
  if (!mask.empty())
    Upload(&d_mask, mask);

  const auto ref_ungated =
      CpuAttentionRef(q_h, g_h, k_dec, v_dec, mask, mask_words, n_tokens,
                      start_pos, heads, false);
  const auto ref_gated =
      CpuAttentionRef(q_h, g_h, k_dec, v_dec, mask, mask_words, n_tokens,
                      start_pos, heads, true);

  // 1) Attention (unsplit & split=4)
  for (const std::uint32_t splits : {1U, kSplits}) {
    q::Attention(
        d_q.get(), d_k.get(), d_v.get(), sparse ? d_mask.get() : nullptr,
        mask_words, d_out.get(), splits > 1 ? d_partials.get() : nullptr,
        splits, n_tokens, d_pos.get(), heads, kKvHeads, kDim, kRatio, nullptr,
        sparse ? d_lists.get() : nullptr, sparse ? d_counts.get() : nullptr,
        list_cap, 0, false, nullptr, nullptr, k_codec, v_codec);
    CheckHip(hipDeviceSynchronize(), "Attention sync");
    const auto got = Download(&d_out, q_h.size());
    double worst = 0.0;
    for (std::size_t i = 0; i < got.size(); ++i)
      worst = std::max(worst,
                       std::fabs(static_cast<double>(got[i] - ref_ungated[i])));
    Require(worst < 2e-5, "Attention splits=" + std::to_string(splits) +
                              " error=" + std::to_string(worst));
  }

  // 2) AttentionBatch (single-session table wrapping same rows)
  {
    std::vector<q::AttentionBatchRow> rows_h;
    for (std::uint32_t t = 0; t < n_tokens; ++t)
      rows_h.push_back({d_pos.get(), t, 0});
    std::vector<q::AttentionBatchSession> sess_h = {
        {d_k.get(), d_v.get(), nullptr, nullptr, d_pos.get(), nullptr, n_tokens,
         0},
    };
    HipBuf<q::AttentionBatchRow> d_rows(rows_h.size());
    HipBuf<q::AttentionBatchSession> d_sess(sess_h.size());
    Upload(&d_rows, rows_h);
    Upload(&d_sess, sess_h);
    q::AttentionBatchTable table{d_rows.get(), d_sess.get()};
    q::AttentionBatch(d_q.get(), sparse ? d_mask.get() : nullptr, mask_words,
                      d_out.get(), d_partials.get(), kSplits, n_tokens, heads,
                      kKvHeads, kDim, kRatio, sparse ? d_lists.get() : nullptr,
                      sparse ? d_counts.get() : nullptr, list_cap, 0, table,
                      nullptr, k_codec, v_codec);
    CheckHip(hipDeviceSynchronize(), "AttentionBatch sync");
    const auto got = Download(&d_out, q_h.size());
    double worst = 0.0;
    for (std::size_t i = 0; i < got.size(); ++i)
      worst = std::max(worst,
                       std::fabs(static_cast<double>(got[i] - ref_ungated[i])));
    Require(worst < 2e-5, "AttentionBatch error=" + std::to_string(worst));
  }

  // 3) WmmaCausalAttention (fused gated causal attention)
  {
    const bool ran = q::WmmaCausalAttention(
        d_q.get(), d_g.get(), d_k.get(), d_v.get(),
        sparse ? d_mask.get() : nullptr, mask_words, d_out.get(), n_tokens,
        start_pos, heads, kKvHeads, kDim, kRatio, nullptr, false, k_codec,
        v_codec);
    Require(ran, "WmmaCausalAttention unexpectedly returned false");
    CheckHip(hipDeviceSynchronize(), "WmmaCausalAttention sync");
    const auto got = Download(&d_out, q_h.size());
    double worst = 0.0;
    for (std::size_t i = 0; i < got.size(); ++i)
      worst = std::max(worst,
                       std::fabs(static_cast<double>(got[i] - ref_gated[i])));
    Require(worst < 2e-2, "WmmaCausalAttention error=" + std::to_string(worst));
  }
}

void CheckContinuationLayoutSizing() {
  qfn::Config c;
  c.num_layers = 40;  // Qwen4-35B-A3B: 10 trunk attention layers + 1 MTP
  c.full_attention_interval = 4;
  c.context_length = 262144;
  c.hidden_size = 2560;
  c.hc_count = 4;
  c.vocab_size = 248320;
  c.num_kv_heads = 2;
  c.head_dim = 256;
  c.indexer_head_dim = 128;
  c.indexer_top_k = 2048;
  c.compress_ratio = 4;
  c.ssm_conv_kernel = 4;
  c.ssm_head_dim = 128;
  c.ssm_num_k_heads = 16;
  c.ssm_num_v_heads = 48;
  c.ple_layer = 1;
  c.ple_ngram_size = 3;
  c.ple_conv_kernel = 4;

  const auto check_case = [&](qfn::KvCodecSpec spec, std::size_t want_k,
                              std::size_t want_v, std::size_t want_mk,
                              std::size_t want_mv) {
    const qfn::ContinuationLayout layout(c, true, 32768, 8, 0, 1, spec);
    for (const auto& comp : layout.Components()) {
      if (comp.part == qfn::ContinuationPart::kKey)
        Require(comp.descriptor.row_bytes == want_k, "kKey row_bytes mismatch");
      if (comp.part == qfn::ContinuationPart::kValue)
        Require(comp.descriptor.row_bytes == want_v,
                "kValue row_bytes mismatch");
      if (comp.part == qfn::ContinuationPart::kDraftKey)
        Require(comp.descriptor.row_bytes == want_mk,
                "kDraftKey row_bytes mismatch");
      if (comp.part == qfn::ContinuationPart::kDraftValue)
        Require(comp.descriptor.row_bytes == want_mv,
                "kDraftValue row_bytes mismatch");
    }
  };
  check_case({kc::RowCodec::kF16, kc::RowCodec::kF16, kc::RowCodec::kF16,
              kc::RowCodec::kF16},
             1024, 1024, 1024, 1024);
  check_case({kc::RowCodec::kQ8_0, kc::RowCodec::kQ8_0, kc::RowCodec::kQ8_0,
              kc::RowCodec::kQ8_0},
             544, 544, 544, 544);
  check_case({kc::RowCodec::kQ8_0, kc::RowCodec::kQ4_0, kc::RowCodec::kQ8_0,
              kc::RowCodec::kQ4_0},
             544, 288, 544, 288);
  check_case({kc::RowCodec::kQ4_0, kc::RowCodec::kQ4_0, kc::RowCodec::kF16,
              kc::RowCodec::kF16},
             288, 288, 1024, 1024);

  // Canonical parser & alias rejection + CanonicalForMtp + BackingPlan checks.
  const auto parsed = qfn::ParseKvCodec("q8_0_q4_0", "f16");
  Require(parsed.k == kc::RowCodec::kQ8_0 && parsed.v == kc::RowCodec::kQ4_0 &&
              parsed.mtp_k == kc::RowCodec::kF16 &&
              parsed.mtp_v == kc::RowCodec::kF16,
          "ParseKvCodec mixed trunk/mtp");
  const auto mtp_only = qfn::ParseKvCodec("f16", "q8_0");
  Require(!mtp_only.IsDefaultF16() &&
              mtp_only.CanonicalForMtp(false).IsDefaultF16(),
          "CanonicalForMtp(false) must ignore unused MTP codec");
  for (const char* invalid : {"bogus", "fp16", "q8", "q8_q4", "q4"}) {
    bool threw = false;
    try {
      (void)qfn::ParseKvCodec(invalid);
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    Require(threw, "ParseKvCodec must reject non-canonical/invalid value");
  }
  {
    bool threw = false;
    try {
      (void)qfn::KvRowBytes(30, kc::RowCodec::kQ8_0);
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    Require(threw, "KvRowBytes must reject non-multiple-of-32 q8_0");
  }
  const qfn::ContinuationLayout f16_layout(c, false, 32768, 8, 0, 1, {});
  const qfn::ContinuationLayout q8_layout(
      c, false, 32768, 8, 0, 1,
      {kc::RowCodec::kQ8_0, kc::RowCodec::kQ8_0, kc::RowCodec::kQ8_0,
       kc::RowCodec::kQ8_0});
  Require(f16_layout.BackingPlan(64ULL << 20, 1).front().block_bytes == 65536U,
          "f16 BackingPlan keeps 64 KiB page");
  Require(q8_layout.BackingPlan(64ULL << 20, 1).front().block_bytes == 16384U,
          "quantized BackingPlan uses 16 KiB page");
}

}  // namespace

int main() {
  try {
    CheckContinuationLayoutSizing();

    for (const auto codec :
         {kc::RowCodec::kF16, kc::RowCodec::kQ8_0, kc::RowCodec::kQ4_0}) {
      CheckStoreKv(codec);
      CheckRerotateQuant(codec);
    }

    const std::pair<kc::RowCodec, kc::RowCodec> pairs[] = {
        {kc::RowCodec::kF16, kc::RowCodec::kF16},
        {kc::RowCodec::kQ8_0, kc::RowCodec::kQ8_0},
        {kc::RowCodec::kQ8_0, kc::RowCodec::kQ4_0},
        {kc::RowCodec::kQ4_0, kc::RowCodec::kQ4_0},
    };
    for (const auto& [k_codec, v_codec] : pairs) {
      for (const std::uint32_t heads : {16U, 24U}) {
        CheckPrepareAndBatch(k_codec, v_codec, heads, false);
        CheckPrepareAndBatch(k_codec, v_codec, heads, true);
        CheckAttentionParity(k_codec, v_codec, heads, 1, 255, false);
        CheckAttentionParity(k_codec, v_codec, heads, 7, 131, false);
        CheckAttentionParity(k_codec, v_codec, heads, 16, 128, true);
        CheckAttentionParity(k_codec, v_codec, heads, 9, 277, true);
      }
      std::cout << "qwen4exp KV codec pair ("
                << qfn::KvCodecName(k_codec, v_codec) << "): PASS\n";
    }
    std::cout << "qwen4exp KV codec ops: ALL PASS\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "FAIL: " << e.what() << '\n';
    return 1;
  }
}
