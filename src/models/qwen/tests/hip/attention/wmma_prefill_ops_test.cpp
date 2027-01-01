// Oracle test for the masked WMMA prefill attention (opt-c177-attn-wmma).
//
// The WMMA kernel replaces the tiled `v_dot2_f32_f16` kernel over the same
// visible key range, with the same FP16 K/V cache, the same causal rule and the
// same gate epilogue. Both carry FP16 operands, so they agree to FP16 output
// precision rather than exactly; a CPU reference in tools/bench puts each of
// them at 2.1e-4 against double precision, so the two agreeing to the same
// order is the correct expectation here.
//
// Covered: a depth-0 chunk, a batch that is not a multiple of the 32-query
// block, a chunk at depth, a depth that is not a multiple of the 16-key tile,
// and the log-sum-exp output path.
//
// `opt-c178-attn-prefetch` reads tile i+1's K and V into a second register set
// while tile i computes, so the cases below also cover the loop lengths where
// that can come apart -- a visible range of exactly one key tile, where the
// prefetch never fires, and of exactly two, where it fires once and the tail
// guard has to suppress it. Every case additionally runs the kernel twice and
// requires the two outputs to be byte-identical, which is what would fail if a
// prefetched register were consumed for the wrong tile or read before it was
// written: stale register contents differ between dispatches, an arithmetic
// mistake would not.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <utility>
#include <vector>

#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_runtime.h>

#include "src/families/qwen/kernels/ops.hpp"
#include "src/models/qwen/tests/hip/support/device.hpp"
#include "src/runtime/hip/hip_utils.hpp"

namespace {

constexpr std::uint32_t kNumHeads = 24;
constexpr std::uint32_t kNumKvHeads = 4;
constexpr std::uint32_t kHeadDim = 256;

class Rng {
public:
  explicit Rng(std::uint32_t seed) : state_(seed) {}
  float Uniform(float lo, float hi) {
    state_ = (state_ * 1664525U) + 1013904223U;
    const float u = static_cast<float>((state_ >> 8) & 0xFFFFU) / 65535.0F;
    return lo + (u * (hi - lo));
  }

private:
  std::uint32_t state_;
};

void Compare(const char* label, const std::vector<float>& got,
             const std::vector<float>& want, double tolerance) {
  double max_abs = 0.0;
  double magnitude = 0.0;
  std::size_t non_finite = 0;
  for (std::size_t i = 0; i < want.size(); ++i) {
    if (!std::isfinite(got[i])) {
      ++non_finite;
      continue;
    }
    max_abs = std::fmax(max_abs, std::fabs(static_cast<double>(got[i]) -
                                           static_cast<double>(want[i])));
    magnitude = std::fmax(magnitude, std::fabs(static_cast<double>(want[i])));
  }
  const double rel = (magnitude > 0.0) ? (max_abs / magnitude) : max_abs;
  std::cout << "  " << label << ": max_abs=" << max_abs
            << " magnitude=" << magnitude << " rel=" << rel
            << " non_finite=" << non_finite << "\n";
  if (non_finite != 0 || rel > tolerance) {
    std::cerr << label
              << ": WMMA prefill attention disagrees with its reference\n";
    std::abort();
  }
}

void RunCase(std::uint32_t start_pos, std::size_t batch_size, bool want_lse,
             std::uint32_t key_begin = 0, std::uint32_t num_heads = kNumHeads) {
  std::cout << "wmma prefill attention: heads=" << num_heads
            << " start_pos=" << start_pos << " batch=" << batch_size
            << " lse=" << (want_lse ? "yes" : "no")
            << " key_begin=" << key_begin << "\n";

  const auto kMaxContext = std::max<std::uint32_t>(
      1024, start_pos + static_cast<std::uint32_t>(batch_size) + 64);
  const std::size_t attention_size =
      static_cast<std::size_t>(num_heads) * kHeadDim;
  const std::size_t kv_size = static_cast<std::size_t>(kNumKvHeads) * kHeadDim;
  const std::size_t total_kv =
      static_cast<std::size_t>(kNumKvHeads) * kMaxContext * kHeadDim;
  const std::size_t q_elements = batch_size * attention_size;
  const std::size_t lse_elements = batch_size * num_heads;

  Rng rng(0xA11CEU ^ (start_pos * 131U) ^
          static_cast<std::uint32_t>(batch_size));
  std::vector<float> h_q(q_elements);
  std::vector<float> h_gate(q_elements);
  std::vector<float> h_k(batch_size * kv_size);
  std::vector<float> h_v(batch_size * kv_size);
  std::vector<float> h_cache(total_kv * 2);
  for (auto& x : h_q) {
    x = rng.Uniform(-1.0F, 1.0F);
  }
  for (auto& x : h_gate) {
    x = rng.Uniform(-2.0F, 2.0F);
  }
  for (auto& x : h_k) {
    x = rng.Uniform(-1.0F, 1.0F);
  }
  for (auto& x : h_v) {
    x = rng.Uniform(-1.0F, 1.0F);
  }
  for (auto& x : h_cache) {
    x = rng.Uniform(-1.0F, 1.0F);
  }

  float* d_q = nullptr;
  float* d_gate = nullptr;
  float* d_k = nullptr;
  float* d_v = nullptr;
  float* d_cache = nullptr;
  void* d_cache_f16 = nullptr;
  float* d_out_ref = nullptr;
  float* d_out_new = nullptr;
  float* d_lse_ref = nullptr;
  float* d_lse_new = nullptr;
  HIP_CHECK(hipMalloc(&d_q, q_elements * sizeof(float)));
  HIP_CHECK(hipMalloc(&d_gate, q_elements * sizeof(float)));
  HIP_CHECK(hipMalloc(&d_k, batch_size * kv_size * sizeof(float)));
  HIP_CHECK(hipMalloc(&d_v, batch_size * kv_size * sizeof(float)));
  HIP_CHECK(hipMalloc(&d_cache, total_kv * 2 * sizeof(float)));
  HIP_CHECK(hipMalloc(&d_cache_f16, total_kv * 2 * sizeof(std::uint16_t)));
  HIP_CHECK(hipMalloc(&d_out_ref, q_elements * sizeof(float)));
  HIP_CHECK(hipMalloc(&d_out_new, q_elements * sizeof(float)));
  HIP_CHECK(hipMalloc(&d_lse_ref, lse_elements * sizeof(float)));
  HIP_CHECK(hipMalloc(&d_lse_new, lse_elements * sizeof(float)));

  const auto upload = [](float* dst, const std::vector<float>& src) {
    HIP_CHECK(hipMemcpy(dst, src.data(), src.size() * sizeof(float),
                        hipMemcpyHostToDevice));
  };
  upload(d_q, h_q);
  upload(d_gate, h_gate);
  upload(d_k, h_k);
  upload(d_v, h_v);
  upload(d_cache, h_cache);
  HIP_CHECK(hipMemset(d_cache_f16, 0, total_kv * 2 * sizeof(std::uint16_t)));

  auto* v_cache = d_cache + total_kv;
  auto* cache_f16_v = static_cast<std::uint16_t*>(d_cache_f16) + total_kv;
  float* lse_ref = want_lse ? d_lse_ref : nullptr;
  float* lse_new = want_lse ? d_lse_new : nullptr;

  // Reference: the tiled kernel, which also packs the FP16 cache. It is written
  // for 24 heads only and must keep rejecting every other shape.
  HIP_CHECK(hipMemset(d_out_ref, 0, q_elements * sizeof(float)));
  const bool tiled = num_heads == kNumHeads;
  if (gufo::hip::LaunchBatchedAttentionTile(
          d_q, d_k, d_v, d_gate, d_cache, v_cache, d_cache_f16, cache_f16_v,
          d_out_ref, /*layer_idx=*/0, start_pos, batch_size, kMaxContext,
          num_heads, kNumKvHeads, kHeadDim, nullptr, lse_ref, key_begin,
          false) != tiled) {
    std::cerr << "tiled attention support changed for " << num_heads
              << " heads\n";
    std::abort();
  }

  // Candidate: the WMMA kernel over the same range. After the tiled kernel the
  // cache is already packed, so suppress the write and prove it reads the same
  // bytes. Without one, WMMA packs the cache itself.
  HIP_CHECK(hipMemset(d_out_new, 0, q_elements * sizeof(float)));
  if (!gufo::hip::LaunchQwenWmmaAttention(
          d_q, d_k, d_v, d_gate, d_cache, v_cache, d_cache_f16, cache_f16_v,
          d_out_new, /*layer_idx=*/0, start_pos, batch_size, kMaxContext,
          num_heads, kNumKvHeads, kHeadDim, nullptr, lse_new, key_begin,
          /*skip_kv_write=*/tiled)) {
    std::cerr << "WMMA attention rejected the production shape\n";
    std::abort();
  }
  // The scalar kernel covers the other shapes. It reads the FP32 cache and has
  // no log-sum-exp output or first key.
  const bool has_reference = tiled || (!want_lse && key_begin == 0);
  if (!tiled && has_reference)
    gufo::hip::LaunchBatchedAttention(
        d_q, d_k, d_v, d_gate, d_cache, v_cache, d_cache_f16, cache_f16_v,
        d_out_ref, /*layer_idx=*/0, start_pos, batch_size, kMaxContext,
        num_heads, kNumKvHeads, kHeadDim, nullptr, /*skip_kv_write=*/true);
  HIP_CHECK(hipDeviceSynchronize());

  std::vector<float> ref(q_elements);
  std::vector<float> got(q_elements);
  HIP_CHECK(hipMemcpy(ref.data(), d_out_ref, q_elements * sizeof(float),
                      hipMemcpyDeviceToHost));
  HIP_CHECK(hipMemcpy(got.data(), d_out_new, q_elements * sizeof(float),
                      hipMemcpyDeviceToHost));
  if (has_reference)
    Compare("context", got, ref, 2e-3);

  // Independent FP64 attention over the original FP32 inputs, before the
  // kernel rounds Q/K/V and probabilities. Include the first and last query
  // of every head so that neither partial causal tiles nor the query-to-KV head
  // mapping can hide behind kernel agreement.
  std::vector<float> oracle, selected, oracle_lse, selected_lse;
  std::vector<float> lse_got(lse_elements);
  if (want_lse)
    HIP_CHECK(hipMemcpy(lse_got.data(), d_lse_new, lse_elements * sizeof(float),
                        hipMemcpyDeviceToHost));
  const std::size_t gqa = num_heads / kNumKvHeads;
  for (const auto row : {std::size_t{0}, batch_size - 1}) {
    const auto end = start_pos + row + 1;
    for (std::size_t head = 0; head < num_heads; ++head) {
      const std::size_t query = row * attention_size + head * kHeadDim;
      const std::size_t cached = head / gqa * kMaxContext * kHeadDim;
      const std::size_t fresh = head / gqa * kHeadDim;
      std::vector<double> scores(end, -INFINITY);
      double maximum = -INFINITY;
      for (std::size_t key = key_begin; key < end; ++key) {
        const float* k_row =
            key < start_pos ? h_cache.data() + cached + key * kHeadDim
                            : h_k.data() + (key - start_pos) * kv_size + fresh;
        double dot = 0;
        for (std::size_t dim = 0; dim < kHeadDim; ++dim)
          dot += double(h_q[query + dim]) * k_row[dim];
        scores[key] = dot / std::sqrt(double(kHeadDim));
        maximum = std::max(maximum, scores[key]);
      }
      double sum = 0;
      std::vector<double> context(kHeadDim);
      for (std::size_t key = key_begin; key < end; ++key) {
        const float* v_row =
            key < start_pos
                ? h_cache.data() + total_kv + cached + key * kHeadDim
                : h_v.data() + (key - start_pos) * kv_size + fresh;
        const double weight = std::exp(scores[key] - maximum);
        sum += weight;
        for (std::size_t dim = 0; dim < kHeadDim; ++dim)
          context[dim] += weight * v_row[dim];
      }
      for (std::size_t dim = 0; dim < kHeadDim; ++dim) {
        double value = sum > 0 ? context[dim] / sum : 0;
        if (!want_lse)
          value /= 1 + std::exp(-double(h_gate[query + dim]));
        oracle.push_back(static_cast<float>(value));
        selected.push_back(got[query + dim]);
      }
      // An empty key range has no finite log-sum-exp to compare.
      if (want_lse && sum > 0) {
        oracle_lse.push_back(static_cast<float>(maximum + std::log(sum)));
        selected_lse.push_back(lse_got[head * batch_size + row]);
      }
    }
  }
  Compare("FP64 original-input oracle", selected, oracle, 2e-3);
  if (want_lse)
    Compare("FP64 log-sum-exp oracle", selected_lse, oracle_lse, 2e-3);

  // Same launch again: the prefetch must not let a register from one tile reach
  // another, which would show up here as run-to-run drift.
  HIP_CHECK(hipMemset(d_out_new, 0, q_elements * sizeof(float)));
  if (!gufo::hip::LaunchQwenWmmaAttention(
          d_q, d_k, d_v, d_gate, d_cache, v_cache, d_cache_f16, cache_f16_v,
          d_out_new, /*layer_idx=*/0, start_pos, batch_size, kMaxContext,
          num_heads, kNumKvHeads, kHeadDim, nullptr, lse_new, key_begin,
          /*skip_kv_write=*/true)) {
    std::cerr << "WMMA attention rejected the production shape on replay\n";
    std::abort();
  }
  HIP_CHECK(hipDeviceSynchronize());
  std::vector<float> again(q_elements);
  HIP_CHECK(hipMemcpy(again.data(), d_out_new, q_elements * sizeof(float),
                      hipMemcpyDeviceToHost));
  if (std::memcmp(again.data(), got.data(), q_elements * sizeof(float)) != 0) {
    std::size_t differing = 0;
    for (std::size_t i = 0; i < q_elements; ++i) {
      differing += (again[i] != got[i]) ? 1 : 0;
    }
    std::cerr << "WMMA prefill attention is not deterministic: " << differing
              << " of " << q_elements << " elements differ between two runs\n";
    std::abort();
  }
  std::cout << "  replay: byte-identical over " << q_elements << " elements\n";

  if (!want_lse && batch_size > 1) {
    // Populate future KV once, then vary only the chunk boundaries. A masked
    // future value must have exactly the same effect as absent padding.
    for (const std::size_t budget : {std::size_t{31}, std::size_t{512}}) {
      for (std::size_t offset = 0; offset < batch_size; offset += budget) {
        const auto count = std::min(budget, batch_size - offset);
        if (!gufo::hip::LaunchQwenWmmaAttention(
                d_q + offset * attention_size, d_k, d_v,
                d_gate + offset * attention_size, d_cache, v_cache, d_cache_f16,
                cache_f16_v, d_out_new + offset * attention_size, 0,
                start_pos + offset, count, kMaxContext, num_heads, kNumKvHeads,
                kHeadDim, nullptr, nullptr, key_begin, true))
          std::abort();
      }
      HIP_CHECK(hipMemcpy(again.data(), d_out_new, q_elements * sizeof(float),
                          hipMemcpyDeviceToHost));
      if (std::memcmp(again.data(), got.data(), q_elements * sizeof(float)) !=
          0) {
        std::cerr << "WMMA attention changed across chunk boundaries: budget="
                  << budget << '\n';
        for (std::size_t i = 0; i < got.size(); ++i)
          if (again[i] != got[i]) {
            std::cerr << "first row=" << i / attention_size
                      << " dim=" << i % attention_size
                      << " got=" << std::hexfloat << again[i]
                      << " expected=" << got[i] << std::defaultfloat << '\n';
            break;
          }
        std::abort();
      }
    }
    std::cout << "  chunk boundaries: byte-identical\n";
  }

  if (start_pos >= 8192 || batch_size >= 1024) {
    const std::size_t length = start_pos + batch_size;
    const std::array<std::size_t, 2> words{
        length * kv_size / 2,
        ((length + 15u) & ~std::size_t{15}) * kv_size / 2};
    std::array<float*, 2> storage{};
    std::array<std::span<float>, 2> work{};
    for (std::size_t i = 0; i < storage.size(); ++i) {
      HIP_CHECK(hipMalloc(&storage[i], (words[i] + 32) * sizeof(float)));
      HIP_CHECK(hipMemset(storage[i], 0xA5, (words[i] + 32) * sizeof(float)));
      work[i] = {storage[i] + 16, words[i]};
    }
    std::vector<float> lse_expected(lse_elements);
    if (want_lse)
      HIP_CHECK(hipMemcpy(lse_expected.data(), d_lse_new,
                          lse_elements * sizeof(float), hipMemcpyDeviceToHost));
    for (const auto [key_heads, value_heads] :
         {std::pair{4u, 4u}, std::pair{3u, 4u}, std::pair{1u, 4u},
          std::pair{4u, 1u}, std::pair{2u, 3u}, std::pair{3u, 2u},
          std::pair{0u, 4u}, std::pair{4u, 0u}}) {
      for (std::size_t i = 0; i < storage.size(); ++i)
        HIP_CHECK(hipMemset(storage[i], 0xA5, (words[i] + 32) * sizeof(float)));
      const std::array<std::size_t, 2> sizes{
          key_heads ? words[0] / kNumKvHeads * key_heads
                    : words[0] / kNumKvHeads - 1,
          value_heads ? words[1] / kNumKvHeads * value_heads
                      : words[1] / kNumKvHeads - 1};
      const auto k_work = work[0].first(sizes[0]);
      const auto v_work = work[1].first(sizes[1]);
      if (!gufo::hip::LaunchQwenWmmaAttention(
              d_q, d_k, d_v, d_gate, d_cache, v_cache, d_cache_f16, cache_f16_v,
              d_out_new, 0, start_pos, batch_size, kMaxContext, num_heads,
              kNumKvHeads, kHeadDim, nullptr, lse_new, key_begin, true, k_work,
              v_work))
        std::abort();
      HIP_CHECK(hipDeviceSynchronize());
      HIP_CHECK(hipMemcpy(again.data(), d_out_new, q_elements * sizeof(float),
                          hipMemcpyDeviceToHost));
      if (std::memcmp(again.data(), got.data(), q_elements * sizeof(float)) !=
          0)
        std::abort();
      if (want_lse) {
        std::vector<float> actual(lse_elements);
        HIP_CHECK(hipMemcpy(actual.data(), d_lse_new,
                            lse_elements * sizeof(float),
                            hipMemcpyDeviceToHost));
        if (std::memcmp(actual.data(), lse_expected.data(),
                        lse_elements * sizeof(float)) != 0)
          std::abort();
      }
      // Final-layer prefill keeps only the tile containing its last token.
      // Check the same query positions with packed and canonical KV, ragged
      // depths/tails, LSE, and every bounded head-group workspace above.
      if (batch_size > 32) {
        const std::size_t first_query = (batch_size - 1) / 32 * 32;
        HIP_CHECK(hipMemset(d_out_new, 0xA5, q_elements * sizeof(float)));
        HIP_CHECK(hipMemset(d_lse_new, 0xA5, lse_elements * sizeof(float)));
        if (!gufo::hip::LaunchQwenWmmaAttention(
                d_q, d_k, d_v, d_gate, d_cache, v_cache, d_cache_f16,
                cache_f16_v, d_out_new, 0, start_pos, batch_size, kMaxContext,
                num_heads, kNumKvHeads, kHeadDim, nullptr, lse_new, key_begin,
                true, k_work, v_work, first_query))
          std::abort();
        HIP_CHECK(hipMemcpy(again.data(), d_out_new, q_elements * sizeof(float),
                            hipMemcpyDeviceToHost));
        const auto first = first_query * attention_size;
        if (std::memcmp(again.data() + first, got.data() + first,
                        (q_elements - first) * sizeof(float)) != 0)
          std::abort();
        const auto* bytes =
            reinterpret_cast<const unsigned char*>(again.data());
        if (!std::all_of(bytes, bytes + first * sizeof(float),
                         [](auto byte) { return byte == 0xA5; }))
          std::abort();
        if (want_lse) {
          std::vector<float> actual(lse_elements);
          HIP_CHECK(hipMemcpy(actual.data(), d_lse_new,
                              lse_elements * sizeof(float),
                              hipMemcpyDeviceToHost));
          for (std::size_t head = 0; head < num_heads; ++head) {
            const auto offset = head * batch_size + first_query;
            if (std::memcmp(actual.data() + offset,
                            lse_expected.data() + offset,
                            (batch_size - first_query) * sizeof(float)) != 0)
              std::abort();
            const auto* prefix = reinterpret_cast<const unsigned char*>(
                actual.data() + head * batch_size);
            if (!std::all_of(prefix, prefix + first_query * sizeof(float),
                             [](auto byte) { return byte == 0xA5; }))
              std::abort();
          }
        }
        // Keep the original complete output for the later oracle comparison.
        upload(d_out_new, got);
        if (want_lse)
          upload(d_lse_new, lse_expected);
      }
      for (std::size_t i = 0; i < storage.size(); ++i) {
        float* data = storage[i];
        std::array<std::uint8_t, 64> first{};
        HIP_CHECK(hipMemcpy(first.data(), data + 16, first.size(),
                            hipMemcpyDeviceToHost));
        const bool untouched = std::all_of(
            first.begin(), first.end(), [](auto byte) { return byte == 0xA5; });
        if (untouched ==
            (key_heads != 0 && value_heads != 0 && batch_size >= 1024 &&
             key_begin < length && key_begin % 16 == 0))
          std::abort();
        for (std::size_t off : {std::size_t{0}, sizes[i] + 16}) {
          std::array<std::uint8_t, 64> guard{};
          HIP_CHECK(hipMemcpy(guard.data(), data + off, guard.size(),
                              hipMemcpyDeviceToHost));
          if (!std::all_of(guard.begin(), guard.end(),
                           [](auto byte) { return byte == 0xA5; }))
            std::abort();
        }
      }
    }
    for (float* data : storage)
      HIP_CHECK(hipFree(data));
    std::cout << "  contiguous heads: exact output/LSE, bounded scratch and "
                 "fallback\n";
  }

  if (want_lse && tiled) {
    std::vector<float> lref(lse_elements);
    std::vector<float> lgot(lse_elements);
    HIP_CHECK(hipMemcpy(lref.data(), d_lse_ref, lse_elements * sizeof(float),
                        hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(lgot.data(), d_lse_new, lse_elements * sizeof(float),
                        hipMemcpyDeviceToHost));
    Compare("log-sum-exp", lgot, lref, 2e-3);
  }

  for (float* p : {d_q, d_gate, d_k, d_v, d_cache, d_out_ref, d_out_new,
                   d_lse_ref, d_lse_new}) {
    HIP_CHECK(hipFree(p));
  }
  HIP_CHECK(hipFree(d_cache_f16));
}

void RunHydragenCascadeCase(std::uint32_t pin_len,
                            std::initializer_list<std::size_t> suffix_lens,
                            std::uint32_t num_heads) {
  std::vector<std::size_t> lens(suffix_lens);
  std::size_t total_batch = 0;
  std::size_t max_len = 0;
  for (const auto len : lens) {
    total_batch += len;
    max_len = std::max(max_len, len);
  }
  std::cout << "wmma hydragen cascade: heads=" << num_heads
            << " pin_len=" << pin_len << " suffixes=" << lens.size()
            << " total_batch=" << total_batch << "\n";

  const std::uint32_t max_context = std::max<std::uint32_t>(
      pin_len + static_cast<std::uint32_t>(max_len) + 16, 64);
  const std::size_t attention_size =
      static_cast<std::size_t>(num_heads) * kHeadDim;
  const std::size_t kv_size = static_cast<std::size_t>(kNumKvHeads) * kHeadDim;
  const std::size_t total_kv =
      static_cast<std::size_t>(kNumKvHeads) * max_context * kHeadDim;

  Rng rng(0xC0DEC0DEU ^ (pin_len * 17U) ^ num_heads);
  std::vector<float> h_q(total_batch * attention_size);
  std::vector<float> h_gate(total_batch * attention_size);
  std::vector<float> h_k(total_batch * kv_size);
  std::vector<float> h_v(total_batch * kv_size);
  std::vector<__half> h_cache_f16(total_kv * 2);
  for (auto& x : h_q)
    x = rng.Uniform(-1.0F, 1.0F);
  for (auto& x : h_gate)
    x = rng.Uniform(-2.0F, 2.0F);
  for (auto& x : h_k)
    x = rng.Uniform(-1.0F, 1.0F);
  for (auto& x : h_v)
    x = rng.Uniform(-1.0F, 1.0F);
  for (std::size_t pos = 0; pos < pin_len; ++pos) {
    for (std::size_t d = 0; d < kv_size; ++d) {
      h_cache_f16[pos * kv_size + d] = __float2half(rng.Uniform(-1.0F, 1.0F));
      h_cache_f16[total_kv + pos * kv_size + d] =
          __float2half(rng.Uniform(-1.0F, 1.0F));
    }
  }

  float *d_q = nullptr, *d_gate = nullptr, *d_k = nullptr, *d_v = nullptr;
  float *d_o_prefix = nullptr, *d_o_cascade = nullptr, *d_o_ref = nullptr;
  float *d_lse_prefix = nullptr, *d_lse_suffix = nullptr;
  __half* d_cache_f16 = nullptr;
  HIP_CHECK(hipMalloc(&d_q, h_q.size() * sizeof(float)));
  HIP_CHECK(hipMalloc(&d_gate, h_gate.size() * sizeof(float)));
  HIP_CHECK(hipMalloc(&d_k, h_k.size() * sizeof(float)));
  HIP_CHECK(hipMalloc(&d_v, h_v.size() * sizeof(float)));
  HIP_CHECK(hipMalloc(&d_o_prefix, h_q.size() * sizeof(float)));
  HIP_CHECK(hipMalloc(&d_o_cascade, h_q.size() * sizeof(float)));
  HIP_CHECK(hipMalloc(&d_o_ref, h_q.size() * sizeof(float)));
  HIP_CHECK(hipMalloc(&d_lse_prefix, static_cast<std::size_t>(num_heads) *
                                         total_batch * sizeof(float)));
  HIP_CHECK(hipMalloc(&d_lse_suffix, static_cast<std::size_t>(num_heads) *
                                         max_len * sizeof(float)));
  HIP_CHECK(hipMalloc(&d_cache_f16, h_cache_f16.size() * sizeof(__half)));

  HIP_CHECK(hipMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float),
                      hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(d_gate, h_gate.data(), h_gate.size() * sizeof(float),
                      hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(d_k, h_k.data(), h_k.size() * sizeof(float),
                      hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(d_v, h_v.data(), h_v.size() * sizeof(float),
                      hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(d_cache_f16, h_cache_f16.data(),
                      h_cache_f16.size() * sizeof(__half),
                      hipMemcpyHostToDevice));

  // Reject invalid key_end contracts.
  if (gufo::hip::LaunchQwenWmmaAttention(
          d_q, d_k, d_v, nullptr, nullptr, nullptr, d_cache_f16,
          d_cache_f16 + total_kv, d_o_prefix, 0, pin_len, total_batch,
          max_context, num_heads, kNumKvHeads, kHeadDim, nullptr, d_lse_prefix,
          0, /*skip_kv_write=*/false, {}, {}, 0, pin_len)) {
    std::cerr << "key_end with skip_kv_write=false must be rejected\n";
    std::abort();
  }
  if (pin_len > 0 &&
      gufo::hip::LaunchQwenWmmaAttention(
          d_q, nullptr, nullptr, nullptr, nullptr, nullptr, d_cache_f16,
          d_cache_f16 + total_kv, d_o_prefix, 0, pin_len - 1, total_batch,
          max_context, num_heads, kNumKvHeads, kHeadDim, nullptr, d_lse_prefix,
          0, /*skip_kv_write=*/true, {}, {}, 0, pin_len)) {
    std::cerr << "key_end with start_pos < key_end must be rejected\n";
    std::abort();
  }
  if (gufo::hip::LaunchQwenWmmaAttention(
          d_q, nullptr, nullptr, nullptr, nullptr, nullptr, d_cache_f16,
          d_cache_f16 + total_kv, d_o_prefix, 0, pin_len, total_batch,
          max_context, num_heads, kNumKvHeads, kHeadDim, nullptr, d_lse_prefix,
          pin_len, /*skip_kv_write=*/true, {}, {}, 0, pin_len)) {
    std::cerr << "key_end with key_begin >= key_end must be rejected\n";
    std::abort();
  }
  if (gufo::hip::LaunchQwenWmmaAttention(
          d_q, nullptr, nullptr, nullptr, nullptr, nullptr, d_cache_f16,
          d_cache_f16 + total_kv, d_o_prefix, 0, max_context + 1, total_batch,
          max_context, num_heads, kNumKvHeads, kHeadDim, nullptr, d_lse_prefix,
          0, /*skip_kv_write=*/true, {}, {}, 0, max_context + 1)) {
    std::cerr << "key_end > max_context must be rejected\n";
    std::abort();
  }

  // Reference: independent single-pass causal WMMA per suffix.
  std::size_t offset = 0;
  for (const auto len : lens) {
    if (!gufo::hip::LaunchQwenWmmaAttention(
            d_q + offset * attention_size, d_k + offset * kv_size,
            d_v + offset * kv_size, d_gate + offset * attention_size, nullptr,
            nullptr, d_cache_f16, d_cache_f16 + total_kv,
            d_o_ref + offset * attention_size, 0, pin_len, len, max_context,
            num_heads, kNumKvHeads, kHeadDim, nullptr, nullptr, 0, false)) {
      std::cerr << "reference single-pass WMMA failed\n";
      std::abort();
    }
    offset += len;
  }

  // Candidate: 1 shared prefix pass + per-suffix local causal pass + merge.
  if (!gufo::hip::LaunchQwenWmmaAttention(
          d_q, nullptr, nullptr, nullptr, nullptr, nullptr, d_cache_f16,
          d_cache_f16 + total_kv, d_o_prefix, 0, pin_len, total_batch,
          max_context, num_heads, kNumKvHeads, kHeadDim, nullptr, d_lse_prefix,
          0, /*skip_kv_write=*/true, {}, {}, 0, /*key_end=*/pin_len)) {
    std::cerr << "shared prefix WMMA failed\n";
    std::abort();
  }
  offset = 0;
  for (const auto len : lens) {
    if (!gufo::hip::LaunchQwenWmmaAttention(
            d_q + offset * attention_size, d_k + offset * kv_size,
            d_v + offset * kv_size, nullptr, nullptr, nullptr, d_cache_f16,
            d_cache_f16 + total_kv, d_o_cascade + offset * attention_size, 0,
            pin_len, len, max_context, num_heads, kNumKvHeads, kHeadDim,
            nullptr, d_lse_suffix, /*key_begin=*/pin_len,
            /*skip_kv_write=*/false)) {
      std::cerr << "local suffix WMMA failed\n";
      std::abort();
    }
    gufo::hip::LaunchMergePrefixSuffixAttention(
        d_o_prefix + offset * attention_size, d_lse_prefix, total_batch, offset,
        d_o_cascade + offset * attention_size, d_lse_suffix,
        d_gate + offset * attention_size, d_o_cascade + offset * attention_size,
        len, num_heads, kHeadDim, nullptr);
    offset += len;
  }
  HIP_CHECK(hipDeviceSynchronize());

  std::vector<float> got(h_q.size()), want(h_q.size());
  HIP_CHECK(hipMemcpy(got.data(), d_o_cascade, got.size() * sizeof(float),
                      hipMemcpyDeviceToHost));
  HIP_CHECK(hipMemcpy(want.data(), d_o_ref, want.size() * sizeof(float),
                      hipMemcpyDeviceToHost));
  Compare("hydragen cascade", got, want, 5e-4);

  // Verify pinned prefix KV bytes [0, pin_len) were never touched.
  std::vector<__half> after_f16(total_kv * 2);
  HIP_CHECK(hipMemcpy(after_f16.data(), d_cache_f16,
                      after_f16.size() * sizeof(__half),
                      hipMemcpyDeviceToHost));
  const std::size_t pinned_elems = static_cast<std::size_t>(pin_len) * kv_size;
  if (std::memcmp(after_f16.data(), h_cache_f16.data(),
                  pinned_elems * sizeof(__half)) != 0 ||
      std::memcmp(after_f16.data() + total_kv, h_cache_f16.data() + total_kv,
                  pinned_elems * sizeof(__half)) != 0) {
    std::cerr << "hydragen cascade mutated pinned prefix KV cache\n";
    std::abort();
  }

  // Verify packed-head (kHeadMajor) and first_query != 0 prefix paths match
  // the unpacked prefix pass byte-for-byte when total_batch >= 1024.
  if (total_batch >= 1024) {
    std::vector<float> prefix_ref(h_q.size());
    std::vector<float> lse_prefix_ref(static_cast<std::size_t>(num_heads) *
                                      total_batch);
    HIP_CHECK(hipMemcpy(prefix_ref.data(), d_o_prefix,
                        prefix_ref.size() * sizeof(float),
                        hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(lse_prefix_ref.data(), d_lse_prefix,
                        lse_prefix_ref.size() * sizeof(float),
                        hipMemcpyDeviceToHost));

    const std::size_t k_words = static_cast<std::size_t>(pin_len) * kv_size / 2;
    const std::size_t v_words =
        ((static_cast<std::size_t>(pin_len) + 15u) & ~std::size_t{15}) *
        kv_size / 2;
    float *d_pk = nullptr, *d_pv = nullptr;
    HIP_CHECK(hipMalloc(&d_pk, k_words * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_pv, v_words * sizeof(float)));
    HIP_CHECK(hipMemset(d_o_prefix, 0xA5, h_q.size() * sizeof(float)));
    HIP_CHECK(
        hipMemset(d_lse_prefix, 0xA5, lse_prefix_ref.size() * sizeof(float)));
    if (!gufo::hip::LaunchQwenWmmaAttention(
            d_q, nullptr, nullptr, nullptr, nullptr, nullptr, d_cache_f16,
            d_cache_f16 + total_kv, d_o_prefix, 0, pin_len, total_batch,
            max_context, num_heads, kNumKvHeads, kHeadDim, nullptr,
            d_lse_prefix, 0, /*skip_kv_write=*/true, {d_pk, k_words},
            {d_pv, v_words}, /*first_query=*/0, /*key_end=*/pin_len)) {
      std::cerr << "packed-head shared prefix WMMA failed\n";
      std::abort();
    }
    HIP_CHECK(hipDeviceSynchronize());
    std::vector<float> packed_got(h_q.size());
    std::vector<float> packed_lse(lse_prefix_ref.size());
    HIP_CHECK(hipMemcpy(packed_got.data(), d_o_prefix,
                        packed_got.size() * sizeof(float),
                        hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(packed_lse.data(), d_lse_prefix,
                        packed_lse.size() * sizeof(float),
                        hipMemcpyDeviceToHost));
    if (std::memcmp(packed_got.data(), prefix_ref.data(),
                    prefix_ref.size() * sizeof(float)) != 0 ||
        std::memcmp(packed_lse.data(), lse_prefix_ref.data(),
                    lse_prefix_ref.size() * sizeof(float)) != 0) {
      std::cerr << "packed-head prefix WMMA disagreed with canonical prefix\n";
      std::abort();
    }

    const std::size_t first_query = (total_batch - 1) / 32 * 32;
    HIP_CHECK(hipMemset(d_o_prefix, 0xA5, h_q.size() * sizeof(float)));
    HIP_CHECK(
        hipMemset(d_lse_prefix, 0xA5, lse_prefix_ref.size() * sizeof(float)));
    if (!gufo::hip::LaunchQwenWmmaAttention(
            d_q, nullptr, nullptr, nullptr, nullptr, nullptr, d_cache_f16,
            d_cache_f16 + total_kv, d_o_prefix, 0, pin_len, total_batch,
            max_context, num_heads, kNumKvHeads, kHeadDim, nullptr,
            d_lse_prefix, 0, /*skip_kv_write=*/true, {d_pk, k_words},
            {d_pv, v_words}, first_query, /*key_end=*/pin_len)) {
      std::cerr << "packed-head first_query prefix WMMA failed\n";
      std::abort();
    }
    HIP_CHECK(hipDeviceSynchronize());
    HIP_CHECK(hipMemcpy(packed_got.data(), d_o_prefix,
                        packed_got.size() * sizeof(float),
                        hipMemcpyDeviceToHost));
    const std::size_t first_elem = first_query * attention_size;
    if (std::memcmp(packed_got.data() + first_elem,
                    prefix_ref.data() + first_elem,
                    (prefix_ref.size() - first_elem) * sizeof(float)) != 0) {
      std::cerr << "first_query prefix WMMA disagreed on retained rows\n";
      std::abort();
    }
    HIP_CHECK(hipFree(d_pk));
    HIP_CHECK(hipFree(d_pv));
    std::cout << "  prefix packed-head & first_query: byte-identical\n";
  }

  for (float* p : {d_q, d_gate, d_k, d_v, d_o_prefix, d_o_cascade, d_o_ref,
                   d_lse_prefix, d_lse_suffix}) {
    HIP_CHECK(hipFree(p));
  }
  HIP_CHECK(hipFree(d_cache_f16));
}

}  // namespace

#endif  // defined(ENGINE_ENABLE_HIP)

int main() {
#if defined(ENGINE_ENABLE_HIP)
  const int device_status =
      gufo::test::GateHipDevice(gufo::test::HipDeviceRequirement::kOptional,
                                "Qwen WMMA prefill attention ops test");
  if (device_status != gufo::test::kHipTestSuccess) {
    return device_status;
  }

  RunCase(0, 256, false);
  // Not a multiple of the 32-query block, so the last block is partly out of
  // range.
  RunCase(0, 100, false);
  // Exactly one key tile visible, so the prefetch never fires.
  RunCase(0, 16, false);
  // Exactly two, so it fires once and then has to be suppressed.
  RunCase(0, 32, false);
  // Large shallow chunks use packed heads too, including a ragged final tile.
  RunCase(0, 1025, false);
  RunCase(0, 2048, true);
  // At depth: the whole visible range, prefix and diagonal, in one pass.
  RunCase(1024, 512, false);
  // A depth that is not a multiple of the 16-key tile.
  RunCase(1500, 128, false);
  // The log-sum-exp path, which also suppresses the gate.
  RunCase(1024, 256, true);
  RunCase(8192, 100, false);
  RunCase(8192, 1023, false);
  RunCase(8192, 1024, false);
  RunCase(32781, 1025, true);
  RunCase(8192, 1024, true, 16);
  RunCase(8192, 1024, true, 17);
  RunCase(8192, 1024, false, 9216);

  // 16 query heads over the same four KV heads (4:1 GQA).
  RunCase(0, 32, false, 0, 16);
  RunCase(0, 100, false, 0, 16);
  RunCase(0, 1025, false, 0, 16);
  RunCase(1500, 128, false, 0, 16);
  RunCase(8192, 1024, false, 0, 16);
  RunCase(8192, 1024, true, 16, 16);
  RunCase(8192, 1024, true, 17, 16);

  // Shared-prefix Hydragen cascade (both 16-head and 24-head, aligned and
  // unaligned pin_len, including batch > max_context - pin_len and packed-head
  // total_batch >= 1024).
  for (const std::uint32_t heads : {16U, 24U}) {
    RunHydragenCascadeCase(10, {17, 35, 1, 48}, heads);
    RunHydragenCascadeCase(256, {32, 40, 15, 64}, heads);
    RunHydragenCascadeCase(517, {29, 33, 41, 37, 25, 44}, heads);
    RunHydragenCascadeCase(256, {260, 260, 260, 260}, heads);
  }

  std::cout << "Qwen WMMA prefill attention ops test passed on gfx1151.\n";
  return 0;
#else
  std::cout << "HIP disabled, skipping Qwen WMMA prefill attention ops test.\n";
  return 77;
#endif
}
