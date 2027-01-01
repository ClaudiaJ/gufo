// GPU test of NemoChonk's quantized MQA KV cache codecs (f16, q8_0,
// q8_0_q4_0, q4_0):
//   1. StoreKvRows and MqaProjEpilogue / MqaProjEpilogueLanes match the
//      portable host codec (`gufo::quant::kv_codec::EncodeRow`) byte for byte.
//   2. AttentionSplitCombine, AttentionSplitCombineLanes, fallback Attention,
//      and WMMA AttentionPrefill (kF16x2 and kF16, dense and sparse) match a
//      float64 CPU reference evaluated on the host-decoded quantized K/V rows.
//   3. StateLayout computes exact per-codec row bytes and ParseKvCodecFromEnv
//      handles all valid and invalid env strings.
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <gufo/ext/experimental/kv_codec.hpp>
#include <random>
#include <span>
#include <stdexcept>
#include <vector>

#include "src/models/nemochonk_nano/hip/nemochonk_kernels.hpp"
#include "src/models/nemochonk_nano/hip/nemochonk_mega_misc.hpp"
#include "src/models/nemochonk_nano/hip/nemochonk_prefill.hpp"
#include "src/models/nemochonk_nano/nemochonk_config.hpp"
#include "src/models/nemochonk_nano/nemochonk_state_layout.hpp"

namespace {

namespace hipk = gufo::models::nemochonk::hipk;
namespace kv = gufo::quant::kv_codec;
using C = gufo::models::nemochonk::Config;
using gufo::models::nemochonk::KvCodecName;
using gufo::models::nemochonk::KvCodecSpec;
using gufo::models::nemochonk::KvRowBytes;
using gufo::models::nemochonk::ParseKvCodec;
using gufo::models::nemochonk::StateLayout;

void CheckHip(hipError_t e, const char* what) {
  if (e != hipSuccess) {
    std::fprintf(stderr, "HIP error (%s): %s\n", what, hipGetErrorString(e));
    std::exit(2);
  }
}

void Require(bool ok, const char* msg) {
  if (!ok) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    std::exit(1);
  }
}

std::vector<float> CpuAttention(const std::vector<float>& q, int ldq,
                                const std::vector<float>& k_dec,
                                const std::vector<float>& v_dec, int pos0,
                                int rows, const std::vector<std::int32_t>* sel,
                                const std::vector<std::int32_t>* count,
                                int sel_ld) {
  std::vector<float> out(static_cast<std::size_t>(rows) * C::kQ, 0.0F);
  const double scale = 1.0 / 16.0;
  for (int t = 0; t < rows; ++t) {
    const int n =
        sel != nullptr ? (*count)[static_cast<std::size_t>(t)] : (pos0 + t + 1);
    for (std::uint32_t h = 0; h < C::kHeads; ++h) {
      std::vector<double> scores(static_cast<std::size_t>(n));
      double m = -1e300;
      const float* qh = q.data() + static_cast<std::size_t>(t) * ldq +
                        static_cast<std::size_t>(h) * C::kHeadDim;
      for (int j = 0; j < n; ++j) {
        const int key = sel != nullptr
                            ? (*sel)[static_cast<std::size_t>(t) * sel_ld + j]
                            : j;
        const float* kr =
            k_dec.data() + static_cast<std::size_t>(key) * C::kHeadDim;
        double dot = 0.0;
        for (std::uint32_t d = 0; d < C::kHeadDim; ++d)
          dot += static_cast<double>(qh[d]) * static_cast<double>(kr[d]);
        const double s = dot * scale;
        scores[static_cast<std::size_t>(j)] = s;
        if (s > m)
          m = s;
      }
      double sum = 0.0;
      for (int j = 0; j < n; ++j) {
        scores[static_cast<std::size_t>(j)] =
            std::exp(scores[static_cast<std::size_t>(j)] - m);
        sum += scores[static_cast<std::size_t>(j)];
      }
      const double inv = 1.0 / sum;
      float* oh = out.data() + static_cast<std::size_t>(t) * C::kQ +
                  static_cast<std::size_t>(h) * C::kHeadDim;
      for (std::uint32_t d = 0; d < C::kHeadDim; ++d) {
        double acc = 0.0;
        for (int j = 0; j < n; ++j) {
          const int key = sel != nullptr
                              ? (*sel)[static_cast<std::size_t>(t) * sel_ld + j]
                              : j;
          acc += scores[static_cast<std::size_t>(j)] *
                 static_cast<double>(
                     v_dec[static_cast<std::size_t>(key) * C::kHeadDim + d]);
        }
        oh[d] = static_cast<float>(acc * inv);
      }
    }
  }
  return out;
}

float MaxAbsDiff(const std::vector<float>& a, const std::vector<float>& b) {
  Require(a.size() == b.size(), "size mismatch in MaxAbsDiff");
  float m = 0.0F;
  for (std::size_t i = 0; i < a.size(); ++i) {
    Require(std::isfinite(a[i]) && std::isfinite(b[i]), "non-finite output");
    m = std::max(m, std::fabs(a[i] - b[i]));
  }
  return m;
}

void TestCodecPair(kv::RowCodec kc, kv::RowCodec vc) {
  const std::string tag = KvCodecName(kc, vc);
  constexpr int kTotalKeys = 128;
  constexpr int kPos0 = 120;
  constexpr int kRows = 8;
  constexpr int kLdProj = C::kQ + C::kHeadDim * 2 + C::kIdxDim;
  constexpr int kOffK = C::kQ;
  constexpr int kOffV = C::kQ + C::kHeadDim;
  constexpr int kOffIdx = C::kQ + C::kHeadDim * 2;
  constexpr int kSelLd = 64;
  constexpr int kSelK = 48;

  std::mt19937 rng(42 + static_cast<unsigned>(kc) * 17U +
                   static_cast<unsigned>(vc) * 31U);
  std::normal_distribution<float> dist(0.0F, 1.5F);

  std::vector<float> h_proj(static_cast<std::size_t>(kTotalKeys) * kLdProj);
  for (float& x : h_proj)
    x = dist(rng);
  // Zero row edge case at row 0.
  for (std::uint32_t d = 0; d < C::kHeadDim; ++d) {
    h_proj[kOffK + d] = 0.0F;
    h_proj[kOffV + d] = 0.0F;
  }

  const std::size_t k_rb = KvRowBytes(kc);
  const std::size_t v_rb = KvRowBytes(vc);

  // Host reference encoded bytes & decoded float32 K/V.
  std::vector<std::byte> ref_k_bytes(static_cast<std::size_t>(kTotalKeys) *
                                     k_rb);
  std::vector<std::byte> ref_v_bytes(static_cast<std::size_t>(kTotalKeys) *
                                     v_rb);
  std::vector<float> dec_k(static_cast<std::size_t>(kTotalKeys) * C::kHeadDim);
  std::vector<float> dec_v(static_cast<std::size_t>(kTotalKeys) * C::kHeadDim);
  for (int r = 0; r < kTotalKeys; ++r) {
    const float* kr =
        h_proj.data() + static_cast<std::size_t>(r) * kLdProj + kOffK;
    const float* vr =
        h_proj.data() + static_cast<std::size_t>(r) * kLdProj + kOffV;
    std::span<std::byte> ko(
        ref_k_bytes.data() + static_cast<std::size_t>(r) * k_rb, k_rb);
    std::span<std::byte> vo(
        ref_v_bytes.data() + static_cast<std::size_t>(r) * v_rb, v_rb);
    kv::EncodeRow({kr, C::kHeadDim}, kc, ko);
    kv::EncodeRow({vr, C::kHeadDim}, vc, vo);
    kv::DecodeRow(ko, kc,
                  {dec_k.data() + static_cast<std::size_t>(r) * C::kHeadDim,
                   C::kHeadDim});
    kv::DecodeRow(vo, vc,
                  {dec_v.data() + static_cast<std::size_t>(r) * C::kHeadDim,
                   C::kHeadDim});
  }

  // Allocate device buffers.
  float* d_proj = nullptr;
  std::byte* d_k_store = nullptr;
  std::byte* d_v_store = nullptr;
  std::byte* d_k_epi = nullptr;
  std::byte* d_v_epi = nullptr;
  __half* d_idx = nullptr;
  float* d_kn_w = nullptr;
  float* d_kn_b = nullptr;
  float* d_out = nullptr;
  float* d_part = nullptr;
  std::int32_t* d_sel = nullptr;
  std::int32_t* d_cnt = nullptr;
  unsigned* h_wait_word = nullptr;
  hipk::WaitBound waits{};

  CheckHip(hipMalloc(&d_proj, h_proj.size() * sizeof(float)), "d_proj");
  CheckHip(hipMemcpy(d_proj, h_proj.data(), h_proj.size() * sizeof(float),
                     hipMemcpyHostToDevice),
           "copy proj");
  CheckHip(hipMalloc(&d_k_store, ref_k_bytes.size()), "d_k_store");
  CheckHip(hipMalloc(&d_v_store, ref_v_bytes.size()), "d_v_store");
  CheckHip(hipMalloc(&d_k_epi, ref_k_bytes.size()), "d_k_epi");
  CheckHip(hipMalloc(&d_v_epi, ref_v_bytes.size()), "d_v_epi");
  CheckHip(hipMalloc(&d_idx, static_cast<std::size_t>(kTotalKeys) * C::kIdxDim *
                                 sizeof(__half)),
           "d_idx");
  CheckHip(hipMalloc(&d_kn_w, C::kIdxDim * sizeof(float)), "d_kn_w");
  CheckHip(hipMalloc(&d_kn_b, C::kIdxDim * sizeof(float)), "d_kn_b");
  std::vector<float> ones(C::kIdxDim, 1.0F);
  std::vector<float> zeros(C::kIdxDim, 0.0F);
  CheckHip(hipMemcpy(d_kn_w, ones.data(), ones.size() * sizeof(float),
                     hipMemcpyHostToDevice),
           "kn_w");
  CheckHip(hipMemcpy(d_kn_b, zeros.data(), zeros.size() * sizeof(float),
                     hipMemcpyHostToDevice),
           "kn_b");
  CheckHip(hipMalloc(&d_out,
                     static_cast<std::size_t>(kRows) * C::kQ * sizeof(float)),
           "d_out");
  CheckHip(hipMalloc(&d_part, static_cast<std::size_t>(32) * kRows * C::kHeads *
                                  (C::kHeadDim + 2) * sizeof(float)),
           "d_part");
  CheckHip(hipHostMalloc(&h_wait_word, sizeof(unsigned), hipHostMallocMapped),
           "wait_word");
  *h_wait_word = 0;
  CheckHip(hipHostGetDevicePointer(reinterpret_cast<void**>(&waits.gave_up),
                                   h_wait_word, 0),
           "wait_dev_ptr");

  // 1a. StoreKvRows byte-for-byte parity vs host EncodeRow.
  hipk::StoreKvRows(nullptr, d_proj + kOffK, kLdProj, d_k_store, C::kHeadDim, 0,
                    kTotalKeys, kc);
  hipk::StoreKvRows(nullptr, d_proj + kOffV, kLdProj, d_v_store, C::kHeadDim, 0,
                    kTotalKeys, vc);
  CheckHip(hipStreamSynchronize(nullptr), "sync StoreKvRows");
  std::vector<std::byte> got_k(ref_k_bytes.size());
  std::vector<std::byte> got_v(ref_v_bytes.size());
  CheckHip(
      hipMemcpy(got_k.data(), d_k_store, got_k.size(), hipMemcpyDeviceToHost),
      "copy got_k");
  CheckHip(
      hipMemcpy(got_v.data(), d_v_store, got_v.size(), hipMemcpyDeviceToHost),
      "copy got_v");
  Require(
      std::memcmp(got_k.data(), ref_k_bytes.data(), ref_k_bytes.size()) == 0,
      "StoreKvRows K bytes mismatch host EncodeRow");
  Require(
      std::memcmp(got_v.data(), ref_v_bytes.data(), ref_v_bytes.size()) == 0,
      "StoreKvRows V bytes mismatch host EncodeRow");

  // 1b. MqaProjEpilogue byte-for-byte parity vs host EncodeRow.
  hipk::MqaProjEpilogue(nullptr, d_proj, kLdProj, kOffK, kOffV, kOffIdx,
                        d_k_epi, d_v_epi, d_idx, 0, kTotalKeys, d_kn_w, d_kn_b,
                        nullptr, 0, nullptr, nullptr, nullptr, 1e-5F, kc, vc);
  CheckHip(hipStreamSynchronize(nullptr), "sync MqaProjEpilogue");
  CheckHip(
      hipMemcpy(got_k.data(), d_k_epi, got_k.size(), hipMemcpyDeviceToHost),
      "copy epi_k");
  CheckHip(
      hipMemcpy(got_v.data(), d_v_epi, got_v.size(), hipMemcpyDeviceToHost),
      "copy epi_v");
  Require(
      std::memcmp(got_k.data(), ref_k_bytes.data(), ref_k_bytes.size()) == 0,
      "MqaProjEpilogue K bytes mismatch host EncodeRow");
  Require(
      std::memcmp(got_v.data(), ref_v_bytes.data(), ref_v_bytes.size()) == 0,
      "MqaProjEpilogue V bytes mismatch host EncodeRow");

  // 1c. MqaProjEpilogueLanes byte-for-byte parity on last kRows.
  CheckHip(hipMemset(d_k_epi, 0, ref_k_bytes.size()), "zero epi_k");
  CheckHip(hipMemset(d_v_epi, 0, ref_v_bytes.size()), "zero epi_v");
  hipk::MqaCacheLanes cache_lanes{};
  cache_lanes.lane[cache_lanes.n++] = {d_k_epi, d_v_epi, d_idx, kPos0, 0};
  cache_lanes.lane[cache_lanes.n++] = {d_k_epi, d_v_epi, d_idx, kPos0 + 3, 3};
  hipk::MqaProjEpilogueLanes(
      nullptr, d_proj + static_cast<std::size_t>(kPos0) * kLdProj, kLdProj,
      kOffK, kOffV, kOffIdx, cache_lanes, kRows, d_kn_w, d_kn_b, nullptr, 0,
      nullptr, nullptr, nullptr, 1e-5F, kc, vc);
  CheckHip(hipStreamSynchronize(nullptr), "sync MqaProjEpilogueLanes");
  CheckHip(
      hipMemcpy(got_k.data(), d_k_epi, got_k.size(), hipMemcpyDeviceToHost),
      "copy lanes_k");
  CheckHip(
      hipMemcpy(got_v.data(), d_v_epi, got_v.size(), hipMemcpyDeviceToHost),
      "copy lanes_v");
  Require(
      std::memcmp(got_k.data() + static_cast<std::size_t>(kPos0) * k_rb,
                  ref_k_bytes.data() + static_cast<std::size_t>(kPos0) * k_rb,
                  static_cast<std::size_t>(kRows) * k_rb) == 0,
      "MqaProjEpilogueLanes K bytes mismatch");
  Require(
      std::memcmp(got_v.data() + static_cast<std::size_t>(kPos0) * v_rb,
                  ref_v_bytes.data() + static_cast<std::size_t>(kPos0) * v_rb,
                  static_cast<std::size_t>(kRows) * v_rb) == 0,
      "MqaProjEpilogueLanes V bytes mismatch");

  // Queries for rows [kPos0, kPos0 + kRows).
  std::vector<float> h_q(static_cast<std::size_t>(kRows) * kLdProj);
  std::memcpy(h_q.data(),
              h_proj.data() + static_cast<std::size_t>(kPos0) * kLdProj,
              h_q.size() * sizeof(float));
  const float* d_q = d_proj + static_cast<std::size_t>(kPos0) * kLdProj;

  const auto ref_dense = CpuAttention(h_q, kLdProj, dec_k, dec_v, kPos0, kRows,
                                      nullptr, nullptr, 0);

  std::vector<float> got_out(static_cast<std::size_t>(kRows) * C::kQ);
  const auto fetch_out = [&] {
    CheckHip(hipStreamSynchronize(nullptr), "sync attn");
    CheckHip(hipMemcpy(got_out.data(), d_out, got_out.size() * sizeof(float),
                       hipMemcpyDeviceToHost),
             "copy out");
  };

  // 2a. AttentionSplitCombine (dense).
  Require(hipk::AttentionSplitCombine(
              nullptr, d_q, kLdProj, d_k_store, d_v_store, kPos0, kRows,
              nullptr, nullptr, 0, d_out, C::kQ, d_part, 0, waits, kc, vc),
          "AttentionSplitCombine did not launch");
  fetch_out();
  const float err_split = MaxAbsDiff(got_out, ref_dense);
  Require(err_split < 5e-4F, "AttentionSplitCombine error too large");

  // 2b. AttentionSplitCombineLanes (dense, split across 2 lanes).
  hipk::AttnLanes attn_lanes{};
  attn_lanes.lane[attn_lanes.n++] = {d_k_store, d_v_store, kPos0, 0, 5, false};
  attn_lanes.lane[attn_lanes.n++] = {d_k_store, d_v_store, kPos0 + 5,
                                     5,         3,         false};
  Require(hipk::AttentionSplitCombineLanes(nullptr, d_q, kLdProj, attn_lanes,
                                           nullptr, nullptr, 0, d_out, C::kQ,
                                           d_part, waits, kc, vc),
          "AttentionSplitCombineLanes did not launch");
  fetch_out();
  const float err_lanes = MaxAbsDiff(got_out, ref_dense);
  Require(err_lanes < 5e-4F, "AttentionSplitCombineLanes error too large");

  // 2c. Fallback AttentionKernel (pass scratch=nullptr).
  hipk::Attention(nullptr, d_q, kLdProj, d_k_store, d_v_store, kPos0, kRows,
                  nullptr, nullptr, 0, d_out, C::kQ, nullptr, 0, waits, kc, vc);
  fetch_out();
  const float err_fallback = MaxAbsDiff(got_out, ref_dense);
  Require(err_fallback < 5e-4F, "Fallback AttentionKernel error too large");

  // 2d. AttentionPrefill (kF16x2, dense).
  hipk::AttentionPrefill(nullptr, d_q, kLdProj, d_k_store, d_v_store, kPos0,
                         kRows, nullptr, nullptr, 0, d_out,
                         hipk::ActPrecision::kF16x2, C::kQ, kc, vc);
  fetch_out();
  const float err_prefill_x2 = MaxAbsDiff(got_out, ref_dense);
  Require(err_prefill_x2 < 5e-3F, "AttentionPrefill(kF16x2) error too large");

  // 2e. AttentionPrefill (kF16, sparse sel/count).
  std::vector<std::int32_t> h_sel(static_cast<std::size_t>(kRows) * kSelLd, 0);
  std::vector<std::int32_t> h_cnt(static_cast<std::size_t>(kRows), kSelK);
  for (int t = 0; t < kRows; ++t) {
    for (int j = 0; j < kSelK; ++j)
      h_sel[static_cast<std::size_t>(t) * kSelLd + j] = (j * 2 + t) % kPos0;
    std::sort(h_sel.begin() + static_cast<std::ptrdiff_t>(t * kSelLd),
              h_sel.begin() + static_cast<std::ptrdiff_t>(t * kSelLd + kSelK));
  }
  CheckHip(hipMalloc(&d_sel, h_sel.size() * sizeof(std::int32_t)), "d_sel");
  CheckHip(hipMalloc(&d_cnt, h_cnt.size() * sizeof(std::int32_t)), "d_cnt");
  CheckHip(hipMemcpy(d_sel, h_sel.data(), h_sel.size() * sizeof(std::int32_t),
                     hipMemcpyHostToDevice),
           "copy sel");
  CheckHip(hipMemcpy(d_cnt, h_cnt.data(), h_cnt.size() * sizeof(std::int32_t),
                     hipMemcpyHostToDevice),
           "copy cnt");
  const auto ref_sparse = CpuAttention(h_q, kLdProj, dec_k, dec_v, kPos0, kRows,
                                       &h_sel, &h_cnt, kSelLd);
  hipk::AttentionPrefill(nullptr, d_q, kLdProj, d_k_store, d_v_store, kPos0,
                         kRows, d_sel, d_cnt, kSelLd, d_out,
                         hipk::ActPrecision::kF16, C::kQ, kc, vc);
  fetch_out();
  const float err_prefill_sp = MaxAbsDiff(got_out, ref_sparse);
  Require(err_prefill_sp < 5e-3F, "AttentionPrefill(sparse) error too large");

  std::printf(
      "[PASS] nemochonk_kv_codec_test [%s]: k=%zuB v=%zuB byte_mismatches=0 "
      "split=%.2e lanes=%.2e fallback=%.2e prefill_x2=%.2e prefill_sp=%.2e\n",
      tag.c_str(), k_rb, v_rb, err_split, err_lanes, err_fallback,
      err_prefill_x2, err_prefill_sp);

  (void)hipFree(d_proj);
  (void)hipFree(d_k_store);
  (void)hipFree(d_v_store);
  (void)hipFree(d_k_epi);
  (void)hipFree(d_v_epi);
  (void)hipFree(d_idx);
  (void)hipFree(d_kn_w);
  (void)hipFree(d_kn_b);
  (void)hipFree(d_out);
  (void)hipFree(d_part);
  (void)hipFree(d_sel);
  (void)hipFree(d_cnt);
  (void)hipHostFree(h_wait_word);
}

void TestStateLayoutAndEnv() {
  C cfg;
  for (int i = 0; i < 8; ++i)
    cfg.blocks.push_back({gufo::models::nemochonk::Mixer::kMqa,
                          gufo::models::nemochonk::Ffn::kMoe});
  const StateLayout f16(cfg, true, KvCodecSpec{});
  const StateLayout q8(cfg, true,
                       KvCodecSpec{kv::RowCodec::kQ8_0, kv::RowCodec::kQ8_0,
                                   kv::RowCodec::kQ8_0, kv::RowCodec::kQ8_0});
  const StateLayout q8q4(cfg, true,
                         KvCodecSpec{kv::RowCodec::kQ8_0, kv::RowCodec::kQ4_0,
                                     kv::RowCodec::kQ8_0, kv::RowCodec::kQ4_0});
  const StateLayout q4(cfg, true,
                       KvCodecSpec{kv::RowCodec::kQ4_0, kv::RowCodec::kQ4_0,
                                   kv::RowCodec::kQ4_0, kv::RowCodec::kQ4_0});
  Require(f16.RowBytesPerToken() == 9U * (512 + 512 + 256), "f16 row bytes");
  Require(q8.RowBytesPerToken() == 9U * (272 + 272 + 256), "q8 row bytes");
  Require(q8q4.RowBytesPerToken() == 9U * (272 + 144 + 256), "q8q4 row bytes");
  Require(q4.RowBytesPerToken() == 9U * (144 + 144 + 256), "q4 row bytes");

  const auto parsed = ParseKvCodec("q8_0_q4_0", "f16");
  Require(parsed.k == kv::RowCodec::kQ8_0 && parsed.v == kv::RowCodec::kQ4_0 &&
              parsed.mtp_k == kv::RowCodec::kF16 &&
              parsed.mtp_v == kv::RowCodec::kF16,
          "ParseKvCodec mixed trunk/mtp");
  const auto inherited = ParseKvCodec("q8_0");
  Require(inherited.k == kv::RowCodec::kQ8_0 &&
              inherited.v == kv::RowCodec::kQ8_0 &&
              inherited.mtp_k == kv::RowCodec::kQ8_0 &&
              inherited.mtp_v == kv::RowCodec::kQ8_0,
          "ParseKvCodec inherits trunk for mtp");
  for (const char* invalid : {"bogus", "fp16", "q8", "q8_q4", "q4"}) {
    bool threw = false;
    try {
      (void)ParseKvCodec(invalid);
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    Require(threw, "ParseKvCodec must reject non-canonical or invalid value");
  }
  const auto f16_plan = f16.BackingPlan(64ULL << 20);
  const auto q8_plan = q8.BackingPlan(64ULL << 20);
  Require(!f16_plan.empty() && f16_plan.front().block_bytes == 65536U,
          "f16 BackingPlan keeps 64 KiB page");
  Require(!q8_plan.empty() && q8_plan.front().block_bytes == 16384U,
          "quantized BackingPlan uses 16 KiB page");
  std::printf(
      "[PASS] nemochonk_kv_codec_test [layout+parse]: f16=%zuB q8=%zuB "
      "q8q4=%zuB q4=%zuB per token (9 MQA layers)\n",
      f16.RowBytesPerToken(), q8.RowBytesPerToken(), q8q4.RowBytesPerToken(),
      q4.RowBytesPerToken());
}

}  // namespace

int main() {
  TestStateLayoutAndEnv();
  TestCodecPair(kv::RowCodec::kF16, kv::RowCodec::kF16);
  TestCodecPair(kv::RowCodec::kQ8_0, kv::RowCodec::kQ8_0);
  TestCodecPair(kv::RowCodec::kQ8_0, kv::RowCodec::kQ4_0);
  TestCodecPair(kv::RowCodec::kQ4_0, kv::RowCodec::kQ4_0);
  return 0;
}
