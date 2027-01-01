#ifndef GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_CONTINUATION_LAYOUT_HPP_
#define GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_CONTINUATION_LAYOUT_HPP_

#include <cstdint>
#include <gufo/ext/adapter.hpp>
#include <gufo/ext/experimental/kv_codec.hpp>
#include <gufo/ext/types.hpp>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "src/families/qwen/qwen4exp_model/config.hpp"
#include "src/families/qwen/qwen4exp_model/model_traits.hpp"
#include "src/families/qwen/qwen4exp_model/ngram.hpp"
#include "src/families/qwen/qwen4exp_model/rope_scaling.hpp"
#include "src/families/qwen/qwen4exp_model/weights.hpp"

namespace gufo::models::qwen4exp {

// State inventory shared by the adapter and its model-local capacity checks.
// IDs refer to this representation, never to an allocation or serving slot.
enum class ContinuationPart {
  kTokens,
  kLogits,
  kMetadata,
  kConvolution,
  kRecurrent,
  kPleHistory,
  kKey,
  kValue,
  kPooledKeys,
  kRawKeys,
  kDraftKey,
  kDraftValue,
  kDraftPooledKeys,
  kDraftRawKeys,
  kDraftResidual,
  kKeptHidden,
  /// The DFlash2 drafter's context window (Dflash2::WindowHeader and rows).
  kDraftWindow,
};

struct ContinuationComponent {
  cache::ComponentDescriptor descriptor;
  ContinuationPart part;
  std::uint32_t layer{0};
};

// Host metadata has an explicit fixed-size representation. It includes the
// model-owned length policy, PLE n-gram tail, hidden frontier and input
// identity. Vision layout is rebuilt from the matching request attachment on
// restoration.
inline constexpr std::size_t kContinuationMetadataBytes = 160;

// Backing classes are the cache's neutral contract (RFC step 6); the layout
// owns the arithmetic that fills them.
using ContinuationBackingClass = cache::BackingClass;

/// Per-tensor KV cache codec selection for trunk attention layers and MTP.
struct KvCodecSpec {
  quant::kv_codec::RowCodec k{quant::kv_codec::RowCodec::kF16};
  quant::kv_codec::RowCodec v{quant::kv_codec::RowCodec::kF16};
  quant::kv_codec::RowCodec mtp_k{quant::kv_codec::RowCodec::kF16};
  quant::kv_codec::RowCodec mtp_v{quant::kv_codec::RowCodec::kF16};

  [[nodiscard]] bool operator==(const KvCodecSpec&) const = default;
  [[nodiscard]] bool IsDefaultF16() const noexcept {
    return k == quant::kv_codec::RowCodec::kF16 &&
           v == quant::kv_codec::RowCodec::kF16 &&
           mtp_k == quant::kv_codec::RowCodec::kF16 &&
           mtp_v == quant::kv_codec::RowCodec::kF16;
  }
  [[nodiscard]] bool IsTrunkF16() const noexcept {
    return k == quant::kv_codec::RowCodec::kF16 &&
           v == quant::kv_codec::RowCodec::kF16;
  }
  /// Canonicalizes MTP codec fields when MTP is absent so disk/RAM cache
  /// identities and snapshot headers do not depend on unused MTP settings.
  [[nodiscard]] constexpr KvCodecSpec CanonicalForMtp(
      bool has_mtp) const noexcept {
    if (has_mtp)
      return *this;
    return {k, v, k, v};
  }
};

/// Row byte stride for `elements` KV coordinates in `codec`.
/// Throws std::invalid_argument if a packed codec is used with `elements % 32
/// != 0`.
[[nodiscard]] constexpr std::size_t KvRowBytes(
    std::size_t elements, quant::kv_codec::RowCodec codec) {
  switch (codec) {
    case quant::kv_codec::RowCodec::kF16:
      return elements * 2U;
    case quant::kv_codec::RowCodec::kQ8_0:
      if (elements % quant::kv_codec::kBlockElements != 0)
        throw std::invalid_argument(
            "qwen4exp: q8_0 KV row width must be a multiple of 32");
      return (elements / quant::kv_codec::kBlockElements) *
             sizeof(quant::kv_codec::BlockQ8_0);
    case quant::kv_codec::RowCodec::kQ4_0:
      if (elements % quant::kv_codec::kBlockElements != 0)
        throw std::invalid_argument(
            "qwen4exp: q4_0 KV row width must be a multiple of 32");
      return (elements / quant::kv_codec::kBlockElements) *
             sizeof(quant::kv_codec::BlockQ4_0);
  }
  throw std::invalid_argument("qwen4exp: unknown KV row codec");
}

[[nodiscard]] std::string KvCodecName(quant::kv_codec::RowCodec k,
                                      quant::kv_codec::RowCodec v);
[[nodiscard]] KvCodecSpec ParseKvCodec(std::string_view trunk,
                                       std::string_view mtp = {});
[[nodiscard]] KvCodecSpec ParseKvCodecFromEnv();

class ContinuationLayout {
public:
  /// `draft_window_bytes`: a DFlash2 session's cached drafter window
  /// (Dflash2::WindowBytes()), zero for none. `trunk_shards`: the ranks that
  /// split every trunk GDN and attention block's heads (TP); each keeps and
  /// caches its share, while the MTP block stays whole.
  ContinuationLayout(const Config&, bool mtp, std::uint32_t context,
                     std::uint32_t kept_rows,
                     std::size_t draft_window_bytes = 0,
                     std::uint32_t trunk_shards = 1, KvCodecSpec kv_codec = {});
  [[nodiscard]] const KvCodecSpec& kv_codec() const noexcept {
    return kv_codec_;
  }
  [[nodiscard]] std::span<const ContinuationComponent> Components() const {
    return components_;
  }
  [[nodiscard]] std::vector<cache::ComponentPosition> Positions(
      std::uint32_t target, std::uint32_t draft, std::uint32_t blocks,
      std::uint32_t draft_blocks) const;
  [[nodiscard]] std::size_t PrivateBytes() const noexcept;
  // Precommitted classes include allocator headroom. Preserve row capacity
  // for independent execution slots and budget checkpoint tails explicitly;
  // remaining capacity extends private-state retention.
  [[nodiscard]] std::vector<ContinuationBackingClass> BackingPlan(
      std::size_t ram_bytes, std::uint32_t concurrency) const;
  // Completed pools contribute indexer_head_dim * sizeof(f16) per block,
  // rather than per token. Returns the exact total at the supplied frontiers.
  [[nodiscard]] std::size_t RowBytes(std::uint32_t target, std::uint32_t draft,
                                     std::uint32_t blocks,
                                     std::uint32_t draft_blocks) const;
  [[nodiscard]] std::uint32_t RawCapacity() const noexcept {
    return raw_capacity_;
  }

private:
  std::uint32_t context_, ratio_, raw_capacity_;
  bool mtp_;
  KvCodecSpec kv_codec_{};
  std::vector<ContinuationComponent> components_;
};

}  // namespace gufo::models::qwen4exp
#endif
