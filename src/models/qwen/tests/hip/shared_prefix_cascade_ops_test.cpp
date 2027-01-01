// End-to-end guard, parity, and alternating-leg speedup test for
// QwenGpuExecutor::ForwardSharedPrefixSuffixHidden (Option 3 unified prefill
// loop + exact Hydragen/FlashInfer prefix-suffix WMMA cascade).
//
// Usage:
//   qwen_shared_prefix_cascade_ops_test --model <qwen.gguf> [--max-context N]
//                                       [--bench]
// Without --model (or GUFO_TEST_QWEN_MODEL), skips cleanly with exit code 77.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#if defined(ENGINE_ENABLE_HIP)
#include "src/formats/gguf/cpp/gguf_reader.hpp"
#include "src/models/qwen/hip/executor.hpp"
#include "src/models/qwen/tests/hip/support/device.hpp"

namespace {

using gufo::core::GgufReader;
using gufo::hip::QwenGpuExecutor;
using gufo::hip::QwenGpuModel;
using gufo::tokenization::TokenId;

void Require(bool cond, const std::string& msg) {
  if (!cond) {
    throw std::runtime_error(msg);
  }
}

template<typename Fn>
void ExpectInvalidArg(Fn&& fn, const std::string& label) {
  bool threw = false;
  try {
    fn();
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  Require(threw, "Expected std::invalid_argument for: " + label);
}

std::vector<TokenId> MakeDeterministicTokens(std::size_t n, std::uint32_t seed,
                                             std::uint32_t vocab_size) {
  std::vector<TokenId> out(n);
  std::uint32_t s = seed;
  const std::uint32_t mod = std::max<std::uint32_t>(1000U, vocab_size / 2);
  for (std::size_t i = 0; i < n; ++i) {
    s = (s * 1664525U) + 1013904223U;
    out[i] = static_cast<TokenId>(100U + ((s >> 8) % mod));
  }
  return out;
}

void PrefillPrefix(QwenGpuExecutor& exec, std::span<const TokenId> prefix) {
  exec.Reset();
  (void)exec.ForwardPromptBatch(prefix, 0, false);
  exec.SaveState(static_cast<std::uint32_t>(prefix.size()));
}

std::vector<float> RunSequential(
    QwenGpuExecutor& exec, std::uint32_t pin_len,
    std::span<const std::span<const TokenId>> suffixes,
    std::size_t hidden_size) {
  std::vector<float> out(suffixes.size() * hidden_size);
  for (std::size_t i = 0; i < suffixes.size(); ++i) {
    exec.RestoreState();
    (void)exec.ForwardPromptBatch(suffixes[i], pin_len, false);
    const auto h = exec.CopyLastHidden();
    Require(h.size() == hidden_size, "CopyLastHidden size mismatch");
    std::memcpy(out.data() + (i * hidden_size), h.data(),
                hidden_size * sizeof(float));
  }
  exec.RestoreState();
  return out;
}

struct DiffStats {
  double max_abs{0.0};
  double max_rel{0.0};
  double min_cos{1.0};
  double norm_max_abs{0.0};
};

DiffStats CompareVectors(std::span<const float> a, std::span<const float> b,
                         std::size_t row_dim) {
  Require(a.size() == b.size() && a.size() % row_dim == 0,
          "vector length mismatch");
  DiffStats st;
  const std::size_t rows = a.size() / row_dim;
  double mag = 0.0;
  for (std::size_t r = 0; r < rows; ++r) {
    const float* ar = a.data() + (r * row_dim);
    const float* br = b.data() + (r * row_dim);
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (std::size_t i = 0; i < row_dim; ++i) {
      Require(std::isfinite(ar[i]) && std::isfinite(br[i]),
              "non-finite hidden");
      st.max_abs =
          std::max(st.max_abs, std::fabs(static_cast<double>(ar[i] - br[i])));
      mag = std::max(mag, std::fabs(static_cast<double>(br[i])));
      dot += static_cast<double>(ar[i]) * static_cast<double>(br[i]);
      na += static_cast<double>(ar[i]) * static_cast<double>(ar[i]);
      nb += static_cast<double>(br[i]) * static_cast<double>(br[i]);
    }
    const double inv_a =
        1.0 / std::sqrt(na / static_cast<double>(row_dim) + 1e-6);
    const double inv_b =
        1.0 / std::sqrt(nb / static_cast<double>(row_dim) + 1e-6);
    for (std::size_t i = 0; i < row_dim; ++i) {
      st.norm_max_abs = std::max(st.norm_max_abs,
                                 std::fabs((ar[i] * inv_a) - (br[i] * inv_b)));
    }
    const double cos_sim =
        (na > 0.0 && nb > 0.0) ? (dot / std::sqrt(na * nb)) : 1.0;
    st.min_cos = std::min(st.min_cos, cos_sim);
  }
  st.max_rel = mag > 0.0 ? (st.max_abs / mag) : st.max_abs;
  return st;
}

}  // namespace

#endif  // defined(ENGINE_ENABLE_HIP)

int main(int argc, char** argv) {
#if defined(ENGINE_ENABLE_HIP)
  std::string model_path;
  if (const char* env_path = std::getenv("GUFO_TEST_QWEN_MODEL");
      env_path != nullptr && *env_path != '\0') {
    model_path = env_path;
  }
  std::uint32_t max_context = 20480;
  bool run_bench = false;
  for (int i = 1; i < argc; ++i) {
    const std::string_view arg(argv[i]);
    if (arg == "--model" && i + 1 < argc) {
      model_path = argv[++i];
    } else if (arg == "--max-context" && i + 1 < argc) {
      max_context = static_cast<std::uint32_t>(std::stoul(argv[++i]));
    } else if (arg == "--bench") {
      run_bench = true;
    }
  }
  if (model_path.empty()) {
    std::cout << "No --model / GUFO_TEST_QWEN_MODEL supplied; skipping.\n";
    return 77;
  }

  const int device_status =
      gufo::test::GateHipDevice(gufo::test::HipDeviceRequirement::kOptional,
                                "Qwen shared-prefix cascade ops test");
  if (device_status != gufo::test::kHipTestSuccess) {
    return device_status;
  }

  try {
    std::string err;
    auto unique_reader = GgufReader::OpenFile(model_path, &err);
    Require(unique_reader != nullptr, "OpenFile failed: " + err);
    std::shared_ptr<const GgufReader> reader(std::move(unique_reader));
    auto model = QwenGpuModel::CreateFromGguf(reader, &err);
    Require(model != nullptr, "CreateFromGguf failed: " + err);
    auto exec = QwenGpuExecutor::Create(model, &err, max_context);
    Require(exec != nullptr, "QwenGpuExecutor::Create failed: " + err);

    const auto& cfg = model->GetConfig();
    const std::size_t hidden = cfg.hidden_size;
    std::cout << "Loaded " << model_path << " (layers=" << cfg.num_layers
              << ", hidden=" << hidden << ", heads=" << cfg.num_attention_heads
              << "/" << cfg.num_key_value_heads << ", max_ctx=" << max_context
              << ", max_batch=" << exec->GetMaxPromptBatch() << ")\n";

    // 1. Guard contract checks.
    const auto s_small = MakeDeterministicTokens(12, 0x111U, cfg.vocab_size);
    const std::vector<std::span<const TokenId>> one_suffix = {s_small};
    ExpectInvalidArg(
        [&] { (void)exec->ForwardSharedPrefixSuffixHidden(16, one_suffix); },
        "no SaveState");

    const auto p32 = MakeDeterministicTokens(32, 0x222U, cfg.vocab_size);
    PrefillPrefix(*exec, p32);
    ExpectInvalidArg(
        [&] { (void)exec->ForwardSharedPrefixSuffixHidden(31, one_suffix); },
        "pin_len - 1 mismatch");
    ExpectInvalidArg(
        [&] { (void)exec->ForwardSharedPrefixSuffixHidden(33, one_suffix); },
        "pin_len + 1 mismatch");
    const std::vector<TokenId> empty_tok;
    const std::vector<std::span<const TokenId>> has_empty = {s_small,
                                                             empty_tok};
    ExpectInvalidArg(
        [&] { (void)exec->ForwardSharedPrefixSuffixHidden(32, has_empty); },
        "empty suffix");
    const std::vector<std::span<const TokenId>> no_suffixes;
    Require(exec->ForwardSharedPrefixSuffixHidden(32, no_suffixes).empty(),
            "empty suffix span must return empty vector");
    {
      const std::size_t max_batch = exec->GetMaxPromptBatch();
      const auto over_batch =
          MakeDeterministicTokens(max_batch + 1, 0x223U, cfg.vocab_size);
      const std::vector<std::span<const TokenId>> over_batch_spans = {
          over_batch};
      ExpectInvalidArg(
          [&] {
            (void)exec->ForwardSharedPrefixSuffixHidden(32, over_batch_spans);
          },
          "total tokens > max_batch");
    }
    std::cout << "[PASS] Guard checks (no SaveState, pin_len+-1, empty suffix, "
                 "empty span, batch overflow)\n";

    // 2. Correctness + pinned-state preservation check (Q=1 exact batch + Q=8
    // mixed).
    {
      const auto p256 = MakeDeterministicTokens(256, 0x333U, cfg.vocab_size);
      PrefillPrefix(*exec, p256);

      // Q=1 isolation check (identical batch_size = 35 on both paths).
      const auto s35 = MakeDeterministicTokens(35, 0x777U, cfg.vocab_size);
      const std::vector<std::span<const TokenId>> q1_spans = {s35};
      const auto q1_seq = RunSequential(*exec, 256, q1_spans, hidden);
      const auto q1_bat = exec->ForwardSharedPrefixSuffixHidden(256, q1_spans);
      const auto q1_st = CompareVectors(q1_bat, q1_seq, hidden);
      std::cout << "[CHECK] P=256 Q=1 (same batch=35): max_abs="
                << q1_st.max_abs << " max_rel=" << q1_st.max_rel
                << " norm_max_abs=" << q1_st.norm_max_abs
                << " min_cos=" << std::setprecision(7) << q1_st.min_cos << "\n";
      Require(
          q1_st.max_abs == 0.0,
          "Q=1 shared-prefix path must be bit-exact vs sequential: max_abs=" +
              std::to_string(q1_st.max_abs));

      std::vector<std::vector<TokenId>> suf_storage;
      std::vector<std::span<const TokenId>> suf_spans;
      for (const std::size_t len :
           {17UL, 35UL, 44UL, 29UL, 61UL, 12UL, 38UL, 50UL}) {
        suf_storage.push_back(MakeDeterministicTokens(
            len, static_cast<std::uint32_t>(0x1000U + suf_storage.size() * 31U),
            cfg.vocab_size));
      }
      for (const auto& v : suf_storage)
        suf_spans.emplace_back(v);

      const auto seq_before = RunSequential(*exec, 256, suf_spans, hidden);
      const auto batched =
          exec->ForwardSharedPrefixSuffixHidden(256, suf_spans);
      const auto seq_after = RunSequential(*exec, 256, suf_spans, hidden);

      const auto preserve = CompareVectors(seq_after, seq_before, hidden);
      Require(preserve.max_abs == 0.0, "Pinned prefix state mutated! max_abs=" +
                                           std::to_string(preserve.max_abs));

      const auto parity = CompareVectors(batched, seq_before, hidden);
      std::cout << "[PASS] P=256 Q=8 mixed lengths: pinned_preserve_max_abs="
                << preserve.max_abs << " parity max_abs=" << parity.max_abs
                << " max_rel=" << parity.max_rel
                << " norm_max_abs=" << parity.norm_max_abs
                << " min_cos=" << std::setprecision(7) << parity.min_cos
                << "\n";
      Require(parity.min_cos > 0.9999 && parity.norm_max_abs < 0.5 &&
                  parity.max_rel < 0.05,
              "Shared-prefix parity out of bounds: cos=" +
                  std::to_string(parity.min_cos) +
                  " norm_max_abs=" + std::to_string(parity.norm_max_abs) +
                  " max_rel=" + std::to_string(parity.max_rel));

      // Mid-layer cancellation must abort cleanly AND restore pinned state.
      int cancel_polls = 0;
      exec->SetCancellationCheck([&] { return ++cancel_polls >= 3; });
      bool cancelled = false;
      try {
        (void)exec->ForwardSharedPrefixSuffixHidden(256, suf_spans);
      } catch (const gufo::hip::QwenPrefillCancelled&) {
        cancelled = true;
      }
      exec->SetCancellationCheck({});
      Require(cancelled, "Expected QwenPrefillCancelled on mid-layer cancel");
      const auto seq_post_cancel = RunSequential(*exec, 256, suf_spans, hidden);
      const auto cancel_preserve =
          CompareVectors(seq_post_cancel, seq_before, hidden);
      Require(cancel_preserve.max_abs == 0.0,
              "Pinned prefix state mutated after cancellation! max_abs=" +
                  std::to_string(cancel_preserve.max_abs));
      std::cout << "[PASS] Mid-layer cancellation restored pinned prefix state "
                   "(max_abs=0)\n";
    }

    // 3. Alternating-leg wall-clock benchmark matrix across (P, Q).
    if (run_bench) {
      std::cout
          << "\n=== Alternating-Leg Benchmark (L_s = 40 tok/question) ===\n";
      std::cout << std::left << std::setw(8) << "P" << std::setw(6) << "Q"
                << std::setw(12) << "seq_ms" << std::setw(12) << "batch_ms"
                << std::setw(10) << "speedup" << std::setw(12) << "min_cos"
                << std::setw(12) << "norm_diff" << "\n";
      for (const std::uint32_t pin_len : {256U, 2048U, 8192U, 16384U}) {
        if (pin_len + 64U > max_context)
          continue;
        const auto prefix =
            MakeDeterministicTokens(pin_len, 0x5000U + pin_len, cfg.vocab_size);
        PrefillPrefix(*exec, prefix);
        for (const std::size_t q_count : {2UL, 4UL, 8UL, 16UL, 32UL}) {
          constexpr std::size_t kSuffixLen = 40;
          if (q_count * kSuffixLen > exec->GetMaxPromptBatch())
            continue;
          std::vector<std::vector<TokenId>> storage;
          std::vector<std::span<const TokenId>> spans;
          storage.reserve(q_count);
          for (std::size_t q = 0; q < q_count; ++q) {
            storage.push_back(MakeDeterministicTokens(
                kSuffixLen, static_cast<std::uint32_t>(0x8000U + q * 97U),
                cfg.vocab_size));
          }
          for (const auto& v : storage)
            spans.emplace_back(v);

          // Warmup + parity check
          const auto seq_ref = RunSequential(*exec, pin_len, spans, hidden);
          const auto bat_ref =
              exec->ForwardSharedPrefixSuffixHidden(pin_len, spans);
          const auto st = CompareVectors(bat_ref, seq_ref, hidden);
          Require(st.min_cos > 0.9999,
                  "Parity failed at P=" + std::to_string(pin_len) +
                      " Q=" + std::to_string(q_count) +
                      " cos=" + std::to_string(st.min_cos));

          // 3 alternating pairs (seq, batch)
          double seq_ms_sum = 0.0;
          double bat_ms_sum = 0.0;
          constexpr int kIters = 3;
          for (int it = 0; it < kIters; ++it) {
            const auto t0 = std::chrono::steady_clock::now();
            (void)RunSequential(*exec, pin_len, spans, hidden);
            const auto t1 = std::chrono::steady_clock::now();
            (void)exec->ForwardSharedPrefixSuffixHidden(pin_len, spans);
            const auto t2 = std::chrono::steady_clock::now();
            seq_ms_sum +=
                std::chrono::duration<double, std::milli>(t1 - t0).count();
            bat_ms_sum +=
                std::chrono::duration<double, std::milli>(t2 - t1).count();
          }
          const double seq_ms = seq_ms_sum / kIters;
          const double bat_ms = bat_ms_sum / kIters;
          const double speedup = seq_ms / bat_ms;
          std::cout << std::left << std::setw(8) << pin_len << std::setw(6)
                    << q_count << std::fixed << std::setprecision(2)
                    << std::setw(12) << seq_ms << std::setw(12) << bat_ms
                    << std::setw(10) << speedup << std::fixed
                    << std::setprecision(6) << std::setw(12) << st.min_cos
                    << std::scientific << std::setprecision(2) << std::setw(12)
                    << st.norm_max_abs << "\n";
        }
      }
    }

    std::cout << "Qwen shared-prefix cascade test PASSED.\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "FAIL: " << e.what() << "\n";
    return 1;
  }
#else
  (void)argc;
  (void)argv;
  return 77;
#endif
}
