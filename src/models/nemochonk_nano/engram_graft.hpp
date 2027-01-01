// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <hip/hip_runtime.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <future>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/models/nemochonk_nano/hip/nemochonk_engram.hpp"

namespace gufo::models::nemochonk {

/// Token ID -> raw UTF-8 bytes callback supplied by NemoChonkRunner (Tekken
/// vocab).
using TokenBytesFn = std::function<std::string_view(std::int32_t)>;

/// Optional Layer-1 Sparse Engram Graft V3 sidecar (Apache-2.0 clean-room).
/// Activated via environment variables:
///   GUFO_ENGRAM_ADAPTER       Path to
///   nemochonk95b_engram_l1_graft_v3.safetensors GUFO_ENGRAM_TABLES Directory
///   with engram-L1.json, tokenizer.json, model-00047 GUFO_ENGRAM_ALPHA Scale
///   factor (default 1.0; 0.0 = bit-exact bypass) GUFO_ENGRAM_MODE normal |
///   disabled | shuffled_hash (default normal) GUFO_ENGRAM_NPU           0 | 1
///   (enable async XDNA2 BfpGemm prefill overlap) GUFO_ENGRAM_NPU_MIN_ROWS  Min
///   rows for NPU offload (default 16) GUFO_ENGRAM_CACHE_MIB     EngramRowCache
///   size in MiB (default 512) GUFO_ENGRAM_PACKED_TABLE  0/off or path to
///   GUFOENG1 interleaved table GUFO_ENGRAM_ODIRECT       0/off to disable
///   O_DIRECT (default 1) GUFO_ENGRAM_IO_URING      0/off to disable io_uring
///   (default 1) GUFO_ENGRAM_DESIGNS       NPU designs root containing bfpgemm/
///   GUFO_ENGRAM_STATS         0 | 1 (print active-gate & latency summary on
///   exit)
class EngramGraft {
public:
  struct Pending {
    Pending() = default;
    Pending(Pending&& other) noexcept
        : active(other.active),
          rows(other.rows),
          used_npu(other.used_npu),
          direct_kv_pinned(other.direct_kv_pinned),
          direct_kv_guard(std::move(other.direct_kv_guard)),
          npu_fallback_e(std::move(other.npu_fallback_e)),
          e_fp32(std::move(other.e_fp32)),
          k_host(std::move(other.k_host)),
          v_host(std::move(other.v_host)),
          valid(std::move(other.valid)),
          done(std::move(other.done)) {
      other.active = false;
      other.direct_kv_pinned = false;
    }
    Pending& operator=(Pending&& other) noexcept {
      if (this != &other) {
        WaitIfPending();
        ReleaseDirectKv();
        active = other.active;
        rows = other.rows;
        used_npu = other.used_npu;
        direct_kv_pinned = other.direct_kv_pinned;
        direct_kv_guard = std::move(other.direct_kv_guard);
        npu_fallback_e = std::move(other.npu_fallback_e);
        e_fp32 = std::move(other.e_fp32);
        k_host = std::move(other.k_host);
        v_host = std::move(other.v_host);
        valid = std::move(other.valid);
        done = std::move(other.done);
        other.active = false;
        other.direct_kv_pinned = false;
      }
      return *this;
    }
    Pending(const Pending&) = delete;
    Pending& operator=(const Pending&) = delete;
    ~Pending() {
      WaitIfPending();
      ReleaseDirectKv();
    }

    void WaitIfPending() noexcept {
      if (done.valid()) {
        try {
          done.wait();
        } catch (...) {
        }
      }
    }

    void ReleaseDirectKv() noexcept {
      if (direct_kv_pinned) {
        if (direct_kv_guard)
          direct_kv_guard->store(false, std::memory_order_release);
        direct_kv_pinned = false;
        direct_kv_guard.reset();
      }
    }

    bool active{false};
    int rows{0};
    bool used_npu{false};
    bool direct_kv_pinned{false};
    std::shared_ptr<std::atomic<bool>> direct_kv_guard;
    std::shared_ptr<std::vector<float>> npu_fallback_e;
    std::vector<float> e_fp32;
    std::vector<float> k_host;
    std::vector<float> v_host;
    std::vector<float> valid;
    std::future<void> done;
  };

  /// Returns nullptr when GUFO_ENGRAM_ADAPTER / GUFO_ENGRAM_TABLES are unset,
  /// or when GUFO_ENGRAM_ALPHA is 0 / GUFO_ENGRAM_MODE is disabled.
  static std::unique_ptr<EngramGraft> CreateFromEnv(hipStream_t stream,
                                                    std::string* error);

  ~EngramGraft();

  EngramGraft(const EngramGraft&) = delete;
  EngramGraft& operator=(const EngramGraft&) = delete;

  /// True when injection must run (alpha != 0.0 and mode != disabled).
  bool IsActive() const noexcept;

  /// True when XDNA2 BfpGemm prefill backend is loaded and enabled.
  bool NpuEnabled() const noexcept;

  /// Folded into BuildIdentity() so prefix caches never mix graft arms.
  std::string CacheKeyDigest() const;

  /// Launch async host lookup (and banded NPU BfpGemm for rows >= npu_min_rows)
  /// overlapped with GPU Embedding + Layer 0 on the persistent worker thread.
  /// `tree_mode` mirrors NemoChonk's speculative verification tree layouts
  /// (0: linear, 1: [a,d0,d1,d0_alt], 2: [a,d0,d1,d1_alt]); `skip_ranges`
  /// holds `[first, end)` token ranges replaced by non-text (vision)
  /// embeddings, and `img_token_id` (>= 0) marks `[IMG]` placeholder tokens so
  /// vision spans stay skipped across prefill/decode chunk boundaries.
  Pending BeginAsync(
      std::span<const std::int32_t> history, std::size_t pos0, int rows,
      const TokenBytesFn& tok_bytes, int tree_mode = 0,
      std::span<const std::pair<std::size_t, std::size_t>> skip_ranges = {},
      std::int32_t img_token_id = -1);

  /// Schedule low-priority, preemptible EngramRowCache lookahead warmup for the
  /// next prefill chunk (runs in 256-token slices with zero e_fp32 bloat).
  void ScheduleLookahead(std::span<const std::int32_t> history_tail,
                         std::span<const std::int32_t> next_tokens,
                         const TokenBytesFn& tok_bytes,
                         std::int32_t img_token_id = -1);

  /// Preempt any in-flight or queued lookahead warmup.
  void CancelLookahead();

  /// Shrink transient wide-prefill device and pinned staging buffers back to
  /// small decode capacity, synchronizing `stream` before freeing.
  void ReleaseWideCap(hipStream_t stream) noexcept;

  /// Join Pending, run HIP projection (if not done on NPU), gate & inject into
  /// mHC stream s2. When `refresh != nullptr`, refreshes Layer-1 HcRead outputs
  /// (`xa`/`xs`) in-place strictly on active rows (`g > 0`) so callers can keep
  /// `sc.hc_read_ready = true` and preserve bit-exact SHUFFLED_HASH parity.
  bool ApplyAfterLayer0(hipStream_t stream, float* sc_streams, int rows,
                        Pending& pending,
                        const hipk::HcReadRefresh* refresh = nullptr);

private:
  EngramGraft();
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace gufo::models::nemochonk
