// SPDX-License-Identifier: Apache-2.0
#include "src/models/nemochonk_nano/engram_graft.hpp"

#include <hipblas/hipblas.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <filesystem>
#include <gufo/ext/experimental/npu.hpp>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "gufo_engram/ds41_tokenizer.hpp"
#include "gufo_engram/sidecar.hpp"
#include "src/models/nemochonk_nano/hip/nemochonk_engram.hpp"

namespace gufo::models::nemochonk {
namespace {

namespace eg = ::gufo::engram;

constexpr int kNpuBandRows = 512;
constexpr std::size_t kLookaheadMaxTokens = 4096;
constexpr std::size_t kLookaheadSliceTokens = 256;
constexpr std::size_t kLookaheadHistoryTail = 96;
constexpr int kDefaultCacheMib = 512;

std::string EnvStr(const char* name) {
  const char* v = std::getenv(name);
  return (v && *v) ? std::string(v) : std::string{};
}

eg::ControlMode ParseMode(const std::string& s) {
  std::string low = s;
  for (char& c : low)
    c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  if (low.empty() || low == "normal" || low == "true")
    return eg::ControlMode::kNormal;
  if (low == "disabled" || low == "off")
    return eg::ControlMode::kDisabled;
  if (low == "shuffled_hash" || low == "shuffled")
    return eg::ControlMode::kShuffledHash;
  throw std::runtime_error("Unknown GUFO_ENGRAM_MODE: " + s);
}

void HipCheck(hipError_t e, const char* what) {
  if (e != hipSuccess) {
    throw std::runtime_error(std::string("nemochonk engram: ") + what + ": " +
                             hipGetErrorString(e));
  }
}

void* DevAlloc(std::size_t bytes, const char* what) {
  void* p = nullptr;
  HipCheck(hipMalloc(&p, bytes), what);
  return p;
}

void* HostAlloc(std::size_t bytes, const char* what) {
  void* p = nullptr;
  HipCheck(hipHostMalloc(&p, bytes, hipHostMallocDefault), what);
  return p;
}

void UpdateMaxAtomic(std::atomic<std::uint64_t>& dst, std::uint64_t val) {
  std::uint64_t cur = dst.load(std::memory_order_relaxed);
  while (val > cur &&
         !dst.compare_exchange_weak(cur, val, std::memory_order_relaxed,
                                    std::memory_order_relaxed)) {
  }
}

}  // namespace

struct EngramGraft::Impl {
  eg::V3Adapter adapter;
  eg::Layer1Hasher hasher;
  std::unique_ptr<eg::Layer1TableStore> store;
  eg::Ds41Tokenizer ds41_tok;
  std::mutex npu_mutex;  // serializes XDNA2 BfpGemm calls only

  float alpha = 1.0f;
  eg::ControlMode mode = eg::ControlMode::kNormal;
  bool npu_enabled = false;
  int npu_min_rows = 16;
  std::uint64_t cache_mib = kDefaultCacheMib;
  bool print_stats = false;
  std::string tables_dir;

  // Device buffers: split KV/valid vs E so NPU path skips unused
  // d_e_fp32/d_e_bf16.
  float* d_norm_e = nullptr;
  float* d_norm_h = nullptr;
  float* d_norm_k = nullptr;
  std::uint16_t* d_w_key = nullptr;
  std::uint16_t* d_w_val = nullptr;
  float* d_e_fp32 = nullptr;
  std::uint16_t* d_e_bf16 = nullptr;
  float* d_k = nullptr;
  float* d_v = nullptr;
  float* d_valid = nullptr;
  float* h_e_fp32 = nullptr;
  float* h_k = nullptr;
  float* h_v = nullptr;
  float* h_valid = nullptr;
  unsigned int* d_active_count = nullptr;
  int dev_cap_kv_rows = 0;
  int host_cap_kv_rows = 0;
  int dev_cap_e_rows = 0;
  hipEvent_t h2d_done = nullptr;
  bool h2d_pending = false;
  std::shared_ptr<std::atomic<bool>> direct_kv_in_use =
      std::make_shared<std::atomic<bool>>(false);
  hipblasHandle_t blas = nullptr;

  // Optional XDNA2 BfpGemm prefill backend (single process-wide Device).
  gufo::npu::Device npu_dev;
  gufo::npu::BfpGemm npu_bfp;
  int npu_id_k = -1;
  int npu_id_v = -1;

  // Persistent worker thread with high-priority active FIFO & preemptible
  // lookahead.
  struct ActiveJob {
    std::function<void()> fn;
    std::promise<void> done;
  };
  struct LookaheadJob {
    std::uint64_t gen = 0;
    std::vector<std::int32_t> history_tail;
    std::vector<std::int32_t> next_tokens;
    TokenBytesFn tok_bytes;
    std::int32_t img_token_id = -1;
  };
  std::mutex work_mu;
  std::condition_variable work_cv;
  std::deque<ActiveJob> active_q;
  std::optional<LookaheadJob> lookahead_job;
  std::atomic<bool> cancel_lookahead{false};
  std::uint64_t lookahead_gen = 0;
  bool stop_worker = false;
  std::thread worker;

  // Dedicated persistent NPU dispatch thread so Layer1TableStore::GatherBatch
  // stays exclusively on `worker` (preserving SINGLE_ISSUER|DEFER_TASKRUN
  // io_uring) while BfpGemm::Run(band_i) overlaps GatherBatch(band_{i+1}).
  std::mutex npu_thr_mu;
  std::condition_variable npu_thr_cv;
  std::function<void()> npu_thr_fn;
  std::exception_ptr npu_thr_err;
  bool npu_thr_busy = false;
  bool npu_thr_stop = false;
  std::thread npu_worker;

  void StartNpuWorker() {
    if (npu_worker.joinable())
      return;
    npu_worker = std::thread([this] {
      for (;;) {
        std::function<void()> fn;
        {
          std::unique_lock lock(npu_thr_mu);
          npu_thr_cv.wait(lock, [&] { return npu_thr_stop || npu_thr_busy; });
          if (npu_thr_stop && !npu_thr_busy)
            return;
          fn = std::move(npu_thr_fn);
        }
        std::exception_ptr err;
        try {
          if (fn)
            fn();
        } catch (...) {
          err = std::current_exception();
        }
        {
          std::lock_guard lock(npu_thr_mu);
          npu_thr_err = err;
          npu_thr_busy = false;
        }
        npu_thr_cv.notify_all();
      }
    });
  }

  void DispatchNpuAsync(std::function<void()> fn) {
    StartNpuWorker();
    {
      std::lock_guard lock(npu_thr_mu);
      npu_thr_fn = std::move(fn);
      npu_thr_err = nullptr;
      npu_thr_busy = true;
    }
    npu_thr_cv.notify_one();
  }

  std::exception_ptr WaitNpuAsync() {
    std::unique_lock lock(npu_thr_mu);
    npu_thr_cv.wait(lock, [&] { return !npu_thr_busy; });
    return std::exchange(npu_thr_err, nullptr);
  }

  void StopNpuWorker() {
    {
      std::lock_guard lock(npu_thr_mu);
      npu_thr_stop = true;
    }
    npu_thr_cv.notify_all();
    if (npu_worker.joinable())
      npu_worker.join();
  }

  // Split prefill vs decode telemetry counters.
  std::atomic<std::uint64_t> total_tokens{0};
  std::atomic<std::uint64_t> npu_calls{0};
  std::atomic<std::uint64_t> npu_tokens{0};
  std::atomic<std::uint64_t> hip_calls{0};
  std::atomic<std::uint64_t> hip_tokens{0};
  std::atomic<std::uint64_t> prefill_calls{0};
  std::atomic<std::uint64_t> prefill_wait_us_sum{0};
  std::atomic<std::uint64_t> prefill_wait_us_max{0};
  std::atomic<std::uint64_t> decode_calls{0};
  std::atomic<std::uint64_t> decode_wait_us_sum{0};
  std::atomic<std::uint64_t> decode_wait_us_max{0};
  std::atomic<std::uint64_t> lookahead_scheduled{0};
  std::atomic<std::uint64_t> lookahead_slices_done{0};

  void StartWorker() {
    if (worker.joinable())
      return;
    worker = std::thread([this] { WorkerLoop(); });
  }

  void StopWorker() {
    {
      std::lock_guard lock(work_mu);
      stop_worker = true;
      cancel_lookahead.store(true, std::memory_order_relaxed);
      lookahead_job.reset();
    }
    work_cv.notify_all();
    if (worker.joinable())
      worker.join();
    StopNpuWorker();
    // Unblock any straggler promises if present.
    while (!active_q.empty()) {
      try {
        active_q.front().done.set_value();
      } catch (...) {
      }
      active_q.pop_front();
    }
  }

  void RunLookaheadJob(const LookaheadJob& job) {
    if (!store || job.next_tokens.empty() || !job.tok_bytes)
      return;
    eg::CausalUtf8Bridge bridge;
    for (std::int32_t tid : job.history_tail) {
      if (cancel_lookahead.load(std::memory_order_relaxed))
        return;
      if (job.img_token_id >= 0 && tid == job.img_token_id) {
        bridge.Reset();
      } else {
        (void)bridge.FeedString(job.tok_bytes(tid));
      }
    }

    const std::size_t total = job.next_tokens.size();
    std::vector<std::string> wins;
    std::vector<std::int64_t> flat_rids;
    wins.reserve(kLookaheadSliceTokens);
    flat_rids.reserve(kLookaheadSliceTokens * eg::kL1Heads);

    for (std::size_t off = 0; off < total; off += kLookaheadSliceTokens) {
      if (cancel_lookahead.load(std::memory_order_relaxed))
        return;
      const std::size_t n = std::min(kLookaheadSliceTokens, total - off);
      wins.resize(n);
      for (std::size_t i = 0; i < n; ++i) {
        const std::int32_t tid = job.next_tokens[off + i];
        if (job.img_token_id >= 0 && tid == job.img_token_id) {
          bridge.Reset();
          wins[i].clear();
        } else {
          wins[i] = bridge.FeedString(job.tok_bytes(tid));
        }
      }
      flat_rids.assign(n * eg::kL1Heads, -1);
#pragma omp parallel for schedule(static) if (n >= 32)
      for (std::size_t i = 0; i < n; ++i) {
        if (cancel_lookahead.load(std::memory_order_relaxed))
          continue;
        if (wins[i].empty())
          continue;
        const auto dids = ds41_tok.Encode(wins[i]);
        if (dids.empty())
          continue;
        const auto rids = hasher.HashDonorIds(dids, mode);
        std::memcpy(flat_rids.data() + i * eg::kL1Heads, rids.data(),
                    sizeof(rids));
      }
      if (cancel_lookahead.load(std::memory_order_relaxed))
        return;
      store->PrefetchRows(flat_rids, &cancel_lookahead);
      lookahead_slices_done.fetch_add(1, std::memory_order_relaxed);
    }
  }

  void WorkerLoop() {
    for (;;) {
      std::optional<ActiveJob> active;
      std::optional<LookaheadJob> la;
      {
        std::unique_lock lock(work_mu);
        work_cv.wait(lock, [this] {
          return stop_worker || !active_q.empty() || lookahead_job.has_value();
        });
        if (stop_worker)
          return;
        if (!active_q.empty()) {
          active = std::move(active_q.front());
          active_q.pop_front();
        } else if (lookahead_job.has_value()) {
          la = std::move(lookahead_job);
          lookahead_job.reset();
          if (la->gen == lookahead_gen) {
            cancel_lookahead.store(false, std::memory_order_relaxed);
          } else {
            la.reset();
          }
        }
      }
      if (active) {
        try {
          active->fn();
          active->done.set_value();
        } catch (...) {
          active->done.set_exception(std::current_exception());
        }
      } else if (la) {
        try {
          RunLookaheadJob(*la);
        } catch (...) {
          // Lookahead warmup is strictly best-effort; never fail inference.
        }
      }
    }
  }

  void EnsureKvCap(hipStream_t stream, int rows) {
    if (rows <= dev_cap_kv_rows)
      return;
    const int new_cap =
        std::max(rows, dev_cap_kv_rows == 0 ? 64 : dev_cap_kv_rows * 2);
    if (d_k || d_v || d_valid || h_valid) {
      if (stream != nullptr) {
        HipCheck(hipStreamSynchronize(stream), "sync before kv grow");
        h2d_pending = false;
      } else if (h2d_pending && h2d_done != nullptr) {
        HipCheck(hipEventSynchronize(h2d_done), "sync before kv grow");
        h2d_pending = false;
      }
      if (d_k)
        (void)hipFree(d_k);
      if (d_v)
        (void)hipFree(d_v);
      if (d_valid)
        (void)hipFree(d_valid);
      if (h_valid)
        (void)hipHostFree(h_valid);
      d_k = nullptr;
      d_v = nullptr;
      d_valid = nullptr;
      h_valid = nullptr;
      dev_cap_kv_rows = 0;
    }
    d_k = static_cast<float*>(
        DevAlloc(std::size_t(new_cap) * eg::kDModel * sizeof(float), "k"));
    d_v = static_cast<float*>(
        DevAlloc(std::size_t(new_cap) * eg::kDModel * sizeof(float), "v"));
    d_valid = static_cast<float*>(
        DevAlloc(std::size_t(new_cap) * sizeof(float), "valid"));
    h_valid = static_cast<float*>(
        HostAlloc(std::size_t(new_cap) * sizeof(float), "h_valid"));
    dev_cap_kv_rows = new_cap;
  }

  void EnsureHostKvCap(hipStream_t stream, int rows) {
    if (rows <= host_cap_kv_rows)
      return;
    const int new_cap =
        std::max(rows, host_cap_kv_rows == 0 ? 64 : host_cap_kv_rows * 2);
    if (h_k || h_v) {
      if (h2d_pending && h2d_done != nullptr) {
        HipCheck(hipEventSynchronize(h2d_done), "sync before host kv grow");
        h2d_pending = false;
      } else if (stream != nullptr) {
        HipCheck(hipStreamSynchronize(stream), "sync before host kv grow");
        h2d_pending = false;
      }
      if (h_k)
        (void)hipHostFree(h_k);
      if (h_v)
        (void)hipHostFree(h_v);
      h_k = nullptr;
      h_v = nullptr;
      host_cap_kv_rows = 0;
    }
    h_k = static_cast<float*>(
        HostAlloc(std::size_t(new_cap) * eg::kDModel * sizeof(float), "h_k"));
    h_v = static_cast<float*>(
        HostAlloc(std::size_t(new_cap) * eg::kDModel * sizeof(float), "h_v"));
    host_cap_kv_rows = new_cap;
  }

  void EnsureECap(hipStream_t stream, int rows) {
    if (rows <= dev_cap_e_rows)
      return;
    const int new_cap =
        std::max(rows, dev_cap_e_rows == 0 ? 64 : dev_cap_e_rows * 2);
    if (d_e_fp32 || d_e_bf16 || h_e_fp32) {
      if (stream != nullptr) {
        HipCheck(hipStreamSynchronize(stream), "sync before e grow");
        h2d_pending = false;
      } else if (h2d_pending && h2d_done != nullptr) {
        HipCheck(hipEventSynchronize(h2d_done), "sync before e grow");
        h2d_pending = false;
      }
      if (d_e_fp32)
        (void)hipFree(d_e_fp32);
      if (d_e_bf16)
        (void)hipFree(d_e_bf16);
      if (h_e_fp32)
        (void)hipHostFree(h_e_fp32);
      d_e_fp32 = nullptr;
      d_e_bf16 = nullptr;
      h_e_fp32 = nullptr;
      dev_cap_e_rows = 0;
    }
    d_e_fp32 = static_cast<float*>(DevAlloc(
        std::size_t(new_cap) * eg::kDEngram * sizeof(float), "e_fp32"));
    d_e_bf16 = static_cast<std::uint16_t*>(DevAlloc(
        std::size_t(new_cap) * eg::kDEngram * sizeof(std::uint16_t), "e_bf16"));
    h_e_fp32 = static_cast<float*>(HostAlloc(
        std::size_t(new_cap) * eg::kDEngram * sizeof(float), "h_e_fp32"));
    dev_cap_e_rows = new_cap;
  }

  void ReleaseWideCap(hipStream_t stream) noexcept {
    const bool free_kv = dev_cap_kv_rows > 512;
    const bool free_hkv =
        host_cap_kv_rows > 512 &&
        !(direct_kv_in_use &&
          direct_kv_in_use->load(std::memory_order_acquire));
    const bool free_e = dev_cap_e_rows > 512;
    if (!free_kv && !free_hkv && !free_e)
      return;
    if (stream != nullptr) {
      (void)hipStreamSynchronize(stream);
      h2d_pending = false;
    } else if (h2d_pending && h2d_done != nullptr) {
      (void)hipEventSynchronize(h2d_done);
      h2d_pending = false;
    }
    if (free_kv) {
      if (d_k)
        (void)hipFree(d_k);
      if (d_v)
        (void)hipFree(d_v);
      if (d_valid)
        (void)hipFree(d_valid);
      if (h_valid)
        (void)hipHostFree(h_valid);
      d_k = nullptr;
      d_v = nullptr;
      d_valid = nullptr;
      h_valid = nullptr;
      dev_cap_kv_rows = 0;
    }
    if (free_hkv) {
      if (h_k)
        (void)hipHostFree(h_k);
      if (h_v)
        (void)hipHostFree(h_v);
      h_k = nullptr;
      h_v = nullptr;
      host_cap_kv_rows = 0;
    }
    if (free_e) {
      if (d_e_fp32)
        (void)hipFree(d_e_fp32);
      if (d_e_bf16)
        (void)hipFree(d_e_bf16);
      if (h_e_fp32)
        (void)hipHostFree(h_e_fp32);
      d_e_fp32 = nullptr;
      d_e_bf16 = nullptr;
      h_e_fp32 = nullptr;
      dev_cap_e_rows = 0;
    }
  }

  ~Impl() {
    StopWorker();
    if (print_stats && d_active_count) {
      unsigned int active = 0;
      (void)hipMemcpy(&active, d_active_count, sizeof(active),
                      hipMemcpyDeviceToHost);
      const auto tot = total_tokens.load();
      const double rate = tot > 0 ? (100.0 * active / tot) : 0.0;
      const auto pf_c = prefill_calls.load();
      const auto dc_c = decode_calls.load();
      const auto tot_c = pf_c + dc_c;
      const auto tot_w = prefill_wait_us_sum.load() + decode_wait_us_sum.load();
      std::fprintf(
          stderr,
          "[engram-v3] mode=%d alpha=%.3f npu=%d tokens=%llu active=%u "
          "(%.3f%%) "
          "npu_calls=%llu (%llu tok) hip_calls=%llu (%llu tok) "
          "avg_wait=%.1f us | prefill_calls=%llu avg_wait=%.1f us "
          "max_wait=%.1f us "
          "| decode_calls=%llu avg_wait=%.1f us max_wait=%.1f us "
          "| lookahead=%llu (%llu slices)\n",
          static_cast<int>(mode), alpha, npu_enabled ? 1 : 0,
          static_cast<unsigned long long>(tot), active, rate,
          static_cast<unsigned long long>(npu_calls.load()),
          static_cast<unsigned long long>(npu_tokens.load()),
          static_cast<unsigned long long>(hip_calls.load()),
          static_cast<unsigned long long>(hip_tokens.load()),
          tot_c > 0 ? double(tot_w) / double(tot_c) : 0.0,
          static_cast<unsigned long long>(pf_c),
          pf_c > 0 ? double(prefill_wait_us_sum.load()) / double(pf_c) : 0.0,
          double(prefill_wait_us_max.load()),
          static_cast<unsigned long long>(dc_c),
          dc_c > 0 ? double(decode_wait_us_sum.load()) / double(dc_c) : 0.0,
          double(decode_wait_us_max.load()),
          static_cast<unsigned long long>(lookahead_scheduled.load()),
          static_cast<unsigned long long>(lookahead_slices_done.load()));
      if (store) {
        const auto h = store->CacheHits();
        const auto m = store->CacheMisses();
        const double hr =
            (h + m) > 0 ? (100.0 * double(h) / double(h + m)) : 0.0;
        std::fprintf(
            stderr,
            "[engram-v3] row_cache hits=%llu misses=%llu (%.2f%%) "
            "cap_rows=%llu "
            "packed=%d uring=%d odirect=%d\n",
            static_cast<unsigned long long>(h),
            static_cast<unsigned long long>(m), hr,
            static_cast<unsigned long long>(store->CacheCapacityRows()),
            store->IsPackedInterleaved() ? 1 : 0, store->UsingIoUring() ? 1 : 0,
            store->UsingDirectIo() ? 1 : 0);
      }
    }
    if (h2d_pending && h2d_done != nullptr) {
      (void)hipEventSynchronize(h2d_done);
      h2d_pending = false;
    }
    if (h2d_done != nullptr)
      (void)hipEventDestroy(h2d_done);
    if (blas)
      (void)hipblasDestroy(blas);
    for (void* p : {static_cast<void*>(h_e_fp32), static_cast<void*>(h_k),
                    static_cast<void*>(h_v), static_cast<void*>(h_valid)}) {
      if (p)
        (void)hipHostFree(p);
    }
    for (void* p : {static_cast<void*>(d_norm_e), static_cast<void*>(d_norm_h),
                    static_cast<void*>(d_norm_k), static_cast<void*>(d_w_key),
                    static_cast<void*>(d_w_val), static_cast<void*>(d_e_fp32),
                    static_cast<void*>(d_e_bf16), static_cast<void*>(d_k),
                    static_cast<void*>(d_v), static_cast<void*>(d_valid),
                    static_cast<void*>(d_active_count)}) {
      if (p)
        (void)hipFree(p);
    }
  }
};

EngramGraft::EngramGraft() : impl_(std::make_unique<Impl>()) {}
EngramGraft::~EngramGraft() = default;

bool EngramGraft::IsActive() const noexcept {
  return impl_ && impl_->alpha != 0.0f &&
         impl_->mode != eg::ControlMode::kDisabled;
}

bool EngramGraft::NpuEnabled() const noexcept {
  return impl_ && impl_->npu_enabled;
}

std::string EngramGraft::CacheKeyDigest() const {
  if (!impl_)
    return "none";
  return impl_->adapter.CacheKeyDigest(impl_->hasher.ManifestSha256(),
                                       impl_->alpha, impl_->adapter.Tau(),
                                       impl_->mode) +
         (impl_->npu_enabled ? ("-npu" + std::to_string(impl_->npu_min_rows))
                             : "-hip");
}

std::unique_ptr<EngramGraft> EngramGraft::CreateFromEnv(hipStream_t stream,
                                                        std::string* error) {
  const std::string adapter_path = EnvStr("GUFO_ENGRAM_ADAPTER");
  const std::string tables_dir = EnvStr("GUFO_ENGRAM_TABLES");
  if (adapter_path.empty() || tables_dir.empty())
    return nullptr;
  try {
    float alpha = 1.0f;
    const std::string alpha_s = EnvStr("GUFO_ENGRAM_ALPHA");
    if (!alpha_s.empty())
      alpha = std::stof(alpha_s);
    if (!std::isfinite(alpha)) {
      if (error)
        *error = "GUFO_ENGRAM_ALPHA must be finite";
      return nullptr;
    }
    const eg::ControlMode mode = ParseMode(EnvStr("GUFO_ENGRAM_MODE"));
    if (alpha == 0.0f || mode == eg::ControlMode::kDisabled)
      return nullptr;

    std::unique_ptr<EngramGraft> g(new EngramGraft());
    auto& d = *g->impl_;
    d.tables_dir = tables_dir;
    d.alpha = alpha;
    d.mode = mode;
    d.print_stats = (EnvStr("GUFO_ENGRAM_STATS") == "1");
    const std::string min_r_s = EnvStr("GUFO_ENGRAM_NPU_MIN_ROWS");
    if (!min_r_s.empty())
      d.npu_min_rows = std::max(1, std::stoi(min_r_s));
    const std::string cache_s = EnvStr("GUFO_ENGRAM_CACHE_MIB");
    if (!cache_s.empty()) {
      d.cache_mib = std::max<std::uint64_t>(16, std::stoull(cache_s));
    }

    d.adapter = eg::V3Adapter::LoadFromSafetensors(adapter_path);
    d.hasher = eg::Layer1Hasher::LoadFromManifest(tables_dir);
    d.ds41_tok = eg::Ds41Tokenizer::LoadFromTokenizerJson(
        std::filesystem::path(tables_dir) / "tokenizer.json");
    d.store = std::make_unique<eg::Layer1TableStore>(d.hasher.TablePath(),
                                                     d.cache_mib << 20);

    // Upload adapter weights (~72 MiB) to GPU.
    d.d_norm_e = static_cast<float*>(DevAlloc(eg::kDEngram * 4, "norm_e"));
    d.d_norm_h = static_cast<float*>(DevAlloc(eg::kDModel * 4, "norm_h"));
    d.d_norm_k = static_cast<float*>(DevAlloc(eg::kDModel * 4, "norm_k"));
    d.d_w_key = static_cast<std::uint16_t*>(
        DevAlloc(std::size_t(eg::kDModel) * eg::kDEngram * 2, "w_key"));
    d.d_w_val = static_cast<std::uint16_t*>(
        DevAlloc(std::size_t(eg::kDModel) * eg::kDEngram * 2, "w_val"));
    d.d_active_count = static_cast<unsigned int*>(
        DevAlloc(sizeof(unsigned int), "active_cnt"));
    HipCheck(hipMemsetAsync(d.d_active_count, 0, sizeof(unsigned int), stream),
             "zero active_cnt");

    const auto wk = d.adapter.WKeyBf16();
    const auto wv = d.adapter.WValBf16();
    const auto ne = d.adapter.NormE();
    const auto nh = d.adapter.NormH();
    const auto nk = d.adapter.NormK();
    HipCheck(hipMemcpyAsync(d.d_norm_e, ne.data(), ne.size_bytes(),
                            hipMemcpyHostToDevice, stream),
             "copy norm_e");
    HipCheck(hipMemcpyAsync(d.d_norm_h, nh.data(), nh.size_bytes(),
                            hipMemcpyHostToDevice, stream),
             "copy norm_h");
    HipCheck(hipMemcpyAsync(d.d_norm_k, nk.data(), nk.size_bytes(),
                            hipMemcpyHostToDevice, stream),
             "copy norm_k");
    HipCheck(hipMemcpyAsync(d.d_w_key, wk.data(), wk.size_bytes(),
                            hipMemcpyHostToDevice, stream),
             "copy w_key");
    HipCheck(hipMemcpyAsync(d.d_w_val, wv.data(), wv.size_bytes(),
                            hipMemcpyHostToDevice, stream),
             "copy w_val");
    HipCheck(hipEventCreateWithFlags(&d.h2d_done, hipEventDisableTiming),
             "create h2d_done event");
    d.EnsureKvCap(stream, 64);
    d.EnsureECap(stream, 64);
    if (hipblasCreate(&d.blas) != HIPBLAS_STATUS_SUCCESS) {
      throw std::runtime_error("hipblasCreate failed");
    }
    HipCheck(hipStreamSynchronize(stream), "engram upload sync");

    if (EnvStr("GUFO_ENGRAM_NPU") == "1") {
      const std::string designs = EnvStr("GUFO_ENGRAM_DESIGNS");
      const std::filesystem::path design_dir =
          designs.empty() ? gufo::npu::FindDesign("bfpgemm")
                          : (std::filesystem::path(designs) / "bfpgemm");
      d.npu_dev = gufo::npu::Device::Open(0);
      d.npu_bfp = gufo::npu::BfpGemm::Open(d.npu_dev, design_dir, 256ull << 20);
      d.npu_id_k = d.npu_bfp.UploadBf16(eg::kDModel, eg::kDEngram, wk);
      d.npu_id_v = d.npu_bfp.UploadBf16(eg::kDModel, eg::kDEngram, wv);
      d.npu_enabled = true;

      // Pre-warm XDNA2 BfpGemm at load so first pp512 doesn't pay ~138 ms cold
      // init.
      constexpr int kWarmRows = 16;
      std::vector<float> e_w(std::size_t(kWarmRows) * eg::kDEngram, 0.0f);
      std::vector<float> k_w(std::size_t(kWarmRows) * eg::kDModel, 0.0f);
      std::vector<float> v_w(std::size_t(kWarmRows) * eg::kDModel, 0.0f);
      const std::array<gufo::npu::BfpGemm::Call, 2> warm_calls = {{
          {d.npu_id_k, e_w.data(), kWarmRows, k_w.data()},
          {d.npu_id_v, e_w.data(), kWarmRows, v_w.data()},
      }};
      d.npu_bfp.Run(warm_calls);
    }

    d.StartWorker();

    std::fprintf(
        stderr,
        "[engram-v3] loaded adapter=%s table=%s packed=%d uring=%d odirect=%d "
        "cache_mib=%llu (cap_rows=%llu) alpha=%.3f mode=%d npu=%d "
        "(min_rows=%d) "
        "tau=%.3f gamma=%.4f stream=s%d\n",
        adapter_path.c_str(), d.hasher.TablePath().c_str(),
        d.store->IsPackedInterleaved() ? 1 : 0, d.store->UsingIoUring() ? 1 : 0,
        d.store->UsingDirectIo() ? 1 : 0,
        static_cast<unsigned long long>(d.cache_mib),
        static_cast<unsigned long long>(d.store->CacheCapacityRows()), d.alpha,
        static_cast<int>(d.mode), d.npu_enabled ? 1 : 0, d.npu_min_rows,
        d.adapter.Tau(), d.adapter.Gamma(), d.adapter.TargetStream());
    return g;
  } catch (const std::exception& e) {
    if (error)
      *error = e.what();
    return nullptr;
  }
}

EngramGraft::Pending EngramGraft::BeginAsync(
    std::span<const std::int32_t> history, std::size_t pos0, int rows,
    const TokenBytesFn& tok_bytes, int tree_mode,
    std::span<const std::pair<std::size_t, std::size_t>> skip_ranges,
    std::int32_t img_token_id) {
  Pending p;
  if (!IsActive() || rows <= 0 || !tok_bytes || history.size() <= pos0)
    return p;

  p.active = true;
  p.rows = rows;
  p.used_npu = impl_->npu_enabled && rows >= impl_->npu_min_rows;

  // Snapshot the token slice [ctx_start, pos0 + rows) so worker never races.
  const std::size_t end_pos =
      std::min(history.size(), pos0 + std::size_t(rows));
  const std::size_t ctx_start =
      std::min(end_pos, pos0 > 96 ? pos0 - 96 : std::size_t{0});
  std::vector<std::int32_t> snap(
      history.begin() + static_cast<std::ptrdiff_t>(ctx_start),
      history.begin() + static_cast<std::ptrdiff_t>(end_pos));
  const std::size_t rel_pos0 = pos0 - ctx_start;
  std::vector<std::pair<std::size_t, std::size_t>> skip_copy;
  if (!skip_ranges.empty()) {
    skip_copy.reserve(skip_ranges.size());
    for (const auto& [first, end] : skip_ranges) {
      if (first < end_pos && end > ctx_start)
        skip_copy.emplace_back(first, end);
    }
  }

  Impl* d = impl_.get();
  p.valid.assign(static_cast<std::size_t>(rows), 0.0f);
  float* k_dst = nullptr;
  float* v_dst = nullptr;
  if (p.used_npu) {
    p.npu_fallback_e = std::make_shared<std::vector<float>>();
    // Banded streaming on NPU path: never allocate full rows * 6144 * 4 e_fp32!
    // Write directly into the persistent pinned staging buffers (h_k / h_v)
    // whenever no other in-flight Pending holds them, eliminating pageable
    // vector allocation and memcpy in ApplyAfterLayer0.
    if (d->direct_kv_in_use &&
        !d->direct_kv_in_use->exchange(true, std::memory_order_acq_rel)) {
      try {
        if (d->h2d_pending && d->h2d_done != nullptr) {
          HipCheck(hipEventSynchronize(d->h2d_done),
                   "sync engram h2d before direct pinned write");
          d->h2d_pending = false;
        }
        d->EnsureHostKvCap(nullptr, rows);
        p.direct_kv_pinned = true;
        p.direct_kv_guard = d->direct_kv_in_use;
        k_dst = d->h_k;
        v_dst = d->h_v;
      } catch (...) {
        d->direct_kv_in_use->store(false, std::memory_order_release);
        throw;
      }
    } else {
      p.k_host.resize(std::size_t(rows) * eg::kDModel);
      p.v_host.resize(std::size_t(rows) * eg::kDModel);
      k_dst = p.k_host.data();
      v_dst = p.v_host.data();
    }
  } else {
    p.e_fp32.resize(std::size_t(rows) * eg::kDEngram);
  }

  Impl::ActiveJob job;
  p.done = job.done.get_future();
  job.fn = [d, snap = std::move(snap), skip_copy = std::move(skip_copy),
            ctx_start, rel_pos0, rows, tree_mode, img_token_id, tok_bytes,
            e_ptr = p.used_npu ? nullptr : p.e_fp32.data(),
            v_ptr = p.valid.data(), used_npu = p.used_npu, k_ptr = k_dst,
            vo_ptr = v_dst, fallback_e = p.npu_fallback_e]() mutable {
    const auto is_skipped = [&](std::size_t abs_pos,
                                std::int32_t tok_id) noexcept {
      if (img_token_id >= 0 && tok_id == img_token_id)
        return true;
      for (const auto& [first, end] : skip_copy) {
        if (abs_pos >= first && abs_pos < end)
          return true;
      }
      return false;
    };
    eg::CausalUtf8Bridge bridge;
    eg::CausalUtf8Bridge alt_parent_bridge;
    bool have_alt_parent = false;
    const int alt_parent_row = (tree_mode == 1) ? 0 : (tree_mode == 2 ? 1 : -1);
    std::vector<std::string> wins(static_cast<std::size_t>(rows));
    std::vector<std::array<std::int64_t, eg::kL1Heads>> batch_rids(
        static_cast<std::size_t>(rows));

    for (std::size_t i = 0; i < rel_pos0 && i < snap.size(); ++i) {
      if (is_skipped(ctx_start + i, snap[i])) {
        bridge.Reset();
      } else {
        (void)bridge.FeedString(tok_bytes(snap[i]));
      }
    }
    for (int r = 0; r < rows; ++r) {
      const std::size_t idx = rel_pos0 + static_cast<std::size_t>(r);
      if (idx >= snap.size())
        continue;
      if (is_skipped(ctx_start + idx, snap[idx])) {
        bridge.Reset();
        if (r == alt_parent_row) {
          alt_parent_bridge = bridge;
          have_alt_parent = true;
        }
        continue;
      }
      if (r == 3 && have_alt_parent) {
        eg::CausalUtf8Bridge alt_bridge = alt_parent_bridge;
        wins[static_cast<std::size_t>(r)] =
            alt_bridge.FeedString(tok_bytes(snap[idx]));
        continue;
      }
      wins[static_cast<std::size_t>(r)] =
          bridge.FeedString(tok_bytes(snap[idx]));
      if (r == alt_parent_row) {
        alt_parent_bridge = bridge;
        have_alt_parent = true;
      }
    }

    const std::array<std::int64_t, eg::kL1Heads> zero_rids{};
#pragma omp parallel for schedule(static) if (rows >= 32)
    for (int r = 0; r < rows; ++r) {
      const auto& win = wins[static_cast<std::size_t>(r)];
      if (win.empty()) {
        batch_rids[static_cast<std::size_t>(r)] = zero_rids;
        continue;
      }
      const auto dids = d->ds41_tok.Encode(win);
      if (dids.empty()) {
        batch_rids[static_cast<std::size_t>(r)] = zero_rids;
        continue;
      }
      v_ptr[r] = 1.0f;
      batch_rids[static_cast<std::size_t>(r)] =
          d->hasher.HashDonorIds(dids, d->mode);
    }

    if (used_npu && k_ptr && vo_ptr) {
      // Stream in 512-row bands matching BfpGemm native band size.
      // Emit native BF16 via Call::x16 (halving host staging bandwidth and
      // eliminating FP32->BF16->FP32 round-trip) and double-buffer
      // GatherBatch(i+1) + RMSNormBf16(i+1) || BfpGemm::Run(i) for multi-band
      // prefills.
      const int max_band = std::min(rows, kNpuBandRows);
      const auto ne = d->adapter.NormE();
      const float eps = d->adapter.Eps();
      std::vector<float> band_e(std::size_t(max_band) * eg::kDEngram);
      const int n_slots = rows > kNpuBandRows ? 2 : 1;
      std::array<std::vector<std::uint16_t>, 2> band_bf16;
      for (int s = 0; s < n_slots; ++s)
        band_bf16[static_cast<std::size_t>(s)].resize(
            std::size_t(max_band) * eg::kDEngram);

      const auto prep_band = [&](int start, int band, int slot) {
        d->store->GatherBatch(
            std::span<const std::array<std::int64_t, eg::kL1Heads>>(
                batch_rids.data() + start, static_cast<std::size_t>(band)),
            band_e.data());
        std::uint16_t* dst_bf16 = band_bf16[static_cast<std::size_t>(slot)].data();
#pragma omp parallel for schedule(static) if (band >= 32)
        for (int r = 0; r < band; ++r) {
          const float* xr = band_e.data() + std::size_t(r) * eg::kDEngram;
          std::uint16_t* orow = dst_bf16 + std::size_t(r) * eg::kDEngram;
          double ss = 0.0;
          for (int i = 0; i < eg::kDEngram; ++i)
            ss += double(xr[i]) * double(xr[i]);
          const float inv =
              1.0f / std::sqrt(static_cast<float>(ss / eg::kDEngram) + eps);
          for (int i = 0; i < eg::kDEngram; ++i)
            orow[i] = eg::Fp32ToBf16(xr[i] * inv * ne[i]);
        }
      };

      prep_band(0, std::min(kNpuBandRows, rows), 0);

      bool npu_failed = false;
      for (int r0 = 0, band_idx = 0; r0 < rows;
           r0 += kNpuBandRows, ++band_idx) {
        const int band = std::min(kNpuBandRows, rows - r0);
        const int cur_slot = band_idx & 1;
        const int next_slot = cur_slot ^ 1;
        const int r_next = r0 + kNpuBandRows;
        const bool has_next = r_next < rows;

        // Dispatch NPU BfpGemm on dedicated persistent npu_worker so
        // GatherBatch stays strictly on `worker` (preserving SINGLE_ISSUER
        // io_uring).
        const std::uint16_t* x16 =
            band_bf16[static_cast<std::size_t>(cur_slot)].data();
        d->DispatchNpuAsync([d, x16, band, r0, k_ptr, vo_ptr] {
          std::lock_guard lock(d->npu_mutex);
          const std::array<gufo::npu::BfpGemm::Call, 2> calls = {{
              {d->npu_id_k, nullptr, band,
               k_ptr + std::size_t(r0) * eg::kDModel, x16, nullptr},
              {d->npu_id_v, nullptr, band,
               vo_ptr + std::size_t(r0) * eg::kDModel, x16, nullptr},
          }};
          d->npu_bfp.Run(calls);
        });

        std::exception_ptr prep_err;
        if (has_next) {
          const int next_band = std::min(kNpuBandRows, rows - r_next);
          try {
            prep_band(r_next, next_band, next_slot);
          } catch (...) {
            prep_err = std::current_exception();
          }
        }

        const std::exception_ptr npu_err = d->WaitNpuAsync();
        if (prep_err)
          std::rethrow_exception(prep_err);
        if (npu_err) {
          try {
            std::rethrow_exception(npu_err);
          } catch (const std::exception& ex) {
            std::fprintf(stderr,
                         "[engram-v3] warning: XDNA2 BfpGemm failed (%s); "
                         "falling back to HIP projection\n",
                         ex.what());
          } catch (...) {
            std::fprintf(stderr,
                         "[engram-v3] warning: XDNA2 BfpGemm failed; "
                         "falling back to HIP projection\n");
          }
          d->npu_enabled = false;
          npu_failed = true;
          break;
        }
      }
      if (npu_failed && fallback_e) {
        fallback_e->resize(std::size_t(rows) * eg::kDEngram);
        d->store->GatherBatch(batch_rids, fallback_e->data());
      }
    } else if (e_ptr) {
      d->store->GatherBatch(batch_rids, e_ptr);
    }
  };

  {
    std::lock_guard lock(d->work_mu);
    d->cancel_lookahead.store(true, std::memory_order_relaxed);
    d->active_q.push_back(std::move(job));
  }
  d->work_cv.notify_one();
  return p;
}

void EngramGraft::ScheduleLookahead(std::span<const std::int32_t> history_tail,
                                    std::span<const std::int32_t> next_tokens,
                                    const TokenBytesFn& tok_bytes,
                                    std::int32_t img_token_id) {
  if (!IsActive() || next_tokens.empty() || !tok_bytes)
    return;
  Impl* d = impl_.get();
  const std::size_t tail_keep =
      std::min<std::size_t>(history_tail.size(), kLookaheadHistoryTail);
  const std::size_t next_keep =
      std::min<std::size_t>(next_tokens.size(), kLookaheadMaxTokens);

  Impl::LookaheadJob job;
  job.history_tail.assign(
      history_tail.end() - static_cast<std::ptrdiff_t>(tail_keep),
      history_tail.end());
  job.next_tokens.assign(
      next_tokens.begin(),
      next_tokens.begin() + static_cast<std::ptrdiff_t>(next_keep));
  job.tok_bytes = tok_bytes;
  job.img_token_id = img_token_id;

  {
    std::lock_guard lock(d->work_mu);
    job.gen = ++d->lookahead_gen;
    d->cancel_lookahead.store(true, std::memory_order_relaxed);
    d->lookahead_job = std::move(job);
  }
  d->lookahead_scheduled.fetch_add(1, std::memory_order_relaxed);
  d->work_cv.notify_one();
}

void EngramGraft::CancelLookahead() {
  if (!impl_)
    return;
  std::lock_guard lock(impl_->work_mu);
  ++impl_->lookahead_gen;
  impl_->cancel_lookahead.store(true, std::memory_order_relaxed);
  impl_->lookahead_job.reset();
}

void EngramGraft::ReleaseWideCap(hipStream_t stream) noexcept {
  if (!impl_)
    return;
  impl_->ReleaseWideCap(stream);
}

bool EngramGraft::ApplyAfterLayer0(hipStream_t stream, float* sc_streams,
                                   int rows, Pending& pending,
                                   const hipk::HcReadRefresh* refresh) {
  if (!pending.active || rows <= 0)
    return false;
  const auto t0 = std::chrono::steady_clock::now();
  if (pending.done.valid())
    pending.done.get();
  const auto t1 = std::chrono::steady_clock::now();
  const auto wait_us = static_cast<std::uint64_t>(
      std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count());

  if (rows >= impl_->npu_min_rows) {
    impl_->prefill_calls.fetch_add(1, std::memory_order_relaxed);
    impl_->prefill_wait_us_sum.fetch_add(wait_us, std::memory_order_relaxed);
    UpdateMaxAtomic(impl_->prefill_wait_us_max, wait_us);
  } else {
    impl_->decode_calls.fetch_add(1, std::memory_order_relaxed);
    impl_->decode_wait_us_sum.fetch_add(wait_us, std::memory_order_relaxed);
    UpdateMaxAtomic(impl_->decode_wait_us_max, wait_us);
  }
  impl_->total_tokens.fetch_add(static_cast<std::uint64_t>(rows),
                                std::memory_order_relaxed);

  // Wait for any previous async H2D copy out of the persistent pinned staging
  // buffers before refilling or growing them.
  if (impl_->h2d_pending && impl_->h2d_done != nullptr) {
    HipCheck(hipEventSynchronize(impl_->h2d_done), "sync engram h2d staging");
    impl_->h2d_pending = false;
  }

  if (pending.used_npu && pending.npu_fallback_e &&
      !pending.npu_fallback_e->empty()) {
    pending.e_fp32 = std::move(*pending.npu_fallback_e);
    pending.used_npu = false;
    pending.ReleaseDirectKv();
  }

  impl_->EnsureKvCap(stream, rows);
  if (pending.used_npu) {
    if (!pending.direct_kv_pinned)
      impl_->EnsureHostKvCap(stream, rows);
  } else {
    impl_->EnsureECap(stream, rows);
  }

  struct RecordH2dGuard {
    Impl* d;
    hipStream_t st;
    bool armed = false;
    ~RecordH2dGuard() {
      if (armed && d->h2d_done != nullptr &&
          hipEventRecord(d->h2d_done, st) == hipSuccess) {
        d->h2d_pending = true;
      }
    }
  } h2d_guard{impl_.get(), stream, false};

  const std::size_t valid_bytes = std::size_t(rows) * sizeof(float);
  std::memcpy(impl_->h_valid, pending.valid.data(), valid_bytes);
  HipCheck(hipMemcpyAsync(impl_->d_valid, impl_->h_valid, valid_bytes,
                          hipMemcpyHostToDevice, stream),
           "copy valid");
  h2d_guard.armed = true;

  if (pending.used_npu) {
    impl_->npu_calls.fetch_add(1, std::memory_order_relaxed);
    impl_->npu_tokens.fetch_add(static_cast<std::uint64_t>(rows),
                                std::memory_order_relaxed);
    const std::size_t kv_bytes =
        std::size_t(rows) * eg::kDModel * sizeof(float);
    if (!pending.direct_kv_pinned) {
      std::memcpy(impl_->h_k, pending.k_host.data(), kv_bytes);
      std::memcpy(impl_->h_v, pending.v_host.data(), kv_bytes);
    }
    HipCheck(hipMemcpyAsync(impl_->d_k, impl_->h_k, kv_bytes,
                            hipMemcpyHostToDevice, stream),
             "copy npu k");
    HipCheck(hipMemcpyAsync(impl_->d_v, impl_->h_v, kv_bytes,
                            hipMemcpyHostToDevice, stream),
             "copy npu v");
    if (impl_->h2d_done != nullptr) {
      HipCheck(hipEventRecord(impl_->h2d_done, stream), "record engram h2d");
      impl_->h2d_pending = true;
      h2d_guard.armed = false;
    }
    pending.ReleaseDirectKv();
  } else {
    impl_->hip_calls.fetch_add(1, std::memory_order_relaxed);
    impl_->hip_tokens.fetch_add(static_cast<std::uint64_t>(rows),
                                std::memory_order_relaxed);
    const std::size_t e_bytes =
        std::size_t(rows) * eg::kDEngram * sizeof(float);
    std::memcpy(impl_->h_e_fp32, pending.e_fp32.data(), e_bytes);
    HipCheck(hipMemcpyAsync(impl_->d_e_fp32, impl_->h_e_fp32, e_bytes,
                            hipMemcpyHostToDevice, stream),
             "copy e_fp32");
    if (impl_->h2d_done != nullptr) {
      HipCheck(hipEventRecord(impl_->h2d_done, stream), "record engram h2d");
      impl_->h2d_pending = true;
      h2d_guard.armed = false;
    }
    hipk::EngramRmsNormBf16(stream, impl_->d_e_fp32, impl_->d_norm_e,
                            impl_->d_e_bf16, rows, impl_->adapter.Eps());
    hipk::EngramProjectBf16(stream, impl_->blas, impl_->d_e_bf16,
                            impl_->d_w_key, impl_->d_k, rows);
    hipk::EngramProjectBf16(stream, impl_->blas, impl_->d_e_bf16,
                            impl_->d_w_val, impl_->d_v, rows);
  }

  hipk::EngramGateInjectS2(
      stream, sc_streams, impl_->d_k, impl_->d_v, impl_->d_valid,
      impl_->d_norm_h, impl_->d_norm_k, impl_->adapter.Eps(),
      impl_->adapter.GateBias(), impl_->adapter.Tau(), impl_->adapter.Gamma(),
      impl_->alpha, rows, impl_->print_stats ? impl_->d_active_count : nullptr,
      refresh);
  pending.active = false;
  return true;
}

}  // namespace gufo::models::nemochonk
