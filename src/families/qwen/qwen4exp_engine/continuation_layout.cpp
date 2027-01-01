#include "src/families/qwen/qwen4exp_engine/continuation_layout.hpp"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>

#include "src/families/qwen/qwen4exp_engine/mtp_policy.hpp"

namespace gufo::models::qwen4exp {
namespace {
using quant::kv_codec::RowCodec;

std::pair<RowCodec, RowCodec> ParseKvPair(std::string_view raw,
                                          const char* env_name) {
  std::string lower(raw);
  std::transform(
      lower.begin(), lower.end(), lower.begin(),
      [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  if (lower.empty() || lower == "f16")
    return {RowCodec::kF16, RowCodec::kF16};
  if (lower == "q8_0")
    return {RowCodec::kQ8_0, RowCodec::kQ8_0};
  if (lower == "q8_0_q4_0")
    return {RowCodec::kQ8_0, RowCodec::kQ4_0};
  if (lower == "q4_0")
    return {RowCodec::kQ4_0, RowCodec::kQ4_0};
  throw std::invalid_argument(std::string("qwen4exp: unsupported ") + env_name +
                              "='" + std::string(raw) +
                              "' (expected f16, q8_0, q8_0_q4_0, or q4_0)");
}

bool IsDraft(ContinuationPart part) {
  return part == ContinuationPart::kDraftKey ||
         part == ContinuationPart::kDraftValue ||
         part == ContinuationPart::kDraftPooledKeys ||
         part == ContinuationPart::kDraftRawKeys ||
         part == ContinuationPart::kDraftResidual;
}
bool IsPool(ContinuationPart part) {
  return part == ContinuationPart::kPooledKeys ||
         part == ContinuationPart::kDraftPooledKeys;
}
}  // namespace

std::string KvCodecName(RowCodec k, RowCodec v) {
  if (k == RowCodec::kF16 && v == RowCodec::kF16)
    return "f16";
  if (k == RowCodec::kQ8_0 && v == RowCodec::kQ8_0)
    return "q8_0";
  if (k == RowCodec::kQ8_0 && v == RowCodec::kQ4_0)
    return "q8_0_q4_0";
  if (k == RowCodec::kQ4_0 && v == RowCodec::kQ4_0)
    return "q4_0";
  throw std::invalid_argument("qwen4exp: unsupported KV codec combination");
}

KvCodecSpec ParseKvCodec(std::string_view trunk, std::string_view mtp) {
  KvCodecSpec spec;
  if (!trunk.empty()) {
    const auto [kc, vc] = ParseKvPair(trunk, "GUFO_KV_CACHE_TYPE");
    spec.k = kc;
    spec.v = vc;
    spec.mtp_k = kc;
    spec.mtp_v = vc;
  }
  if (!mtp.empty()) {
    const auto [kc, vc] = ParseKvPair(mtp, "GUFO_MTP_KV_CACHE_TYPE");
    spec.mtp_k = kc;
    spec.mtp_v = vc;
  }
  return spec;
}

KvCodecSpec ParseKvCodecFromEnv() {
  const char* trunk = std::getenv("GUFO_KV_CACHE_TYPE");
  const char* mtp = std::getenv("GUFO_MTP_KV_CACHE_TYPE");
  return ParseKvCodec(trunk ? std::string_view(trunk) : std::string_view{},
                      mtp ? std::string_view(mtp) : std::string_view{});
}

ContinuationLayout::ContinuationLayout(const Config& c, bool mtp,
                                       std::uint32_t context,
                                       std::uint32_t kept_rows,
                                       std::size_t draft_window_bytes,
                                       std::uint32_t trunk_shards,
                                       KvCodecSpec kv_codec)
    : context_(context),
      ratio_(c.compress_ratio),
      mtp_(mtp),
      kv_codec_(kv_codec.CanonicalForMtp(mtp)) {
  if (!context || context > c.MaxContextLength() || !ratio_ ||
      !c.full_attention_interval || !c.num_layers || !c.AttentionKvDim() ||
      !c.indexer_head_dim || !c.indexer_top_k || !c.ssm_conv_kernel ||
      !c.ssm_head_dim || !c.ssm_num_v_heads || !c.HcDim() || !c.vocab_size ||
      (mtp && !kept_rows) || !trunk_shards ||
      c.ssm_num_k_heads % trunk_shards || c.ssm_num_v_heads % trunk_shards ||
      c.num_kv_heads % trunk_shards ||
      (!kv_codec_.IsDefaultF16() && c.head_dim != 256))
    throw std::invalid_argument("invalid qwen4exp continuation geometry");
  // This rank's trunk heads, as the device model keeps them.
  const std::size_t key_dim =
      std::size_t{c.ssm_num_k_heads / trunk_shards} * c.ssm_head_dim;
  const std::size_t value_heads = c.ssm_num_v_heads / trunk_shards;
  const std::size_t conv_channels = 2 * key_dim + value_heads * c.ssm_head_dim;
  const std::size_t kv_dim =
      std::size_t{c.num_kv_heads / trunk_shards} * c.head_dim;
  // Every pass pools the indexer blocks it completes, so a frontier keeps at
  // most one incomplete block of raw keys.
  raw_capacity_ = std::min(context, std::max(ratio_ - 1, 1U));
  const auto add = [&](ContinuationPart part, std::size_t row,
                       std::size_t state, std::uint32_t layer = 0) {
    const auto id = static_cast<std::uint32_t>(components_.size() + 1);
    components_.push_back({{{id},
                            1,
                            row ? cache::ComponentKind::kAppendRows
                                : cache::ComponentKind::kPrivateState,
                            row,
                            row ? cache::Rows{256} : 0,
                            state},
                           part,
                           layer});
  };
  add(ContinuationPart::kTokens, sizeof(std::int32_t), 0);
  add(ContinuationPart::kLogits, 0, std::size_t{c.vocab_size} * sizeof(float));
  add(ContinuationPart::kMetadata, 0, kContinuationMetadataBytes);
  for (std::uint32_t layer = 0; layer < c.num_layers; ++layer) {
    if (c.IsLinearLayer(layer)) {
      add(ContinuationPart::kConvolution, 0,
          std::size_t{c.ssm_conv_kernel - 1} * conv_channels * sizeof(float),
          layer);
      add(ContinuationPart::kRecurrent, 0,
          value_heads * c.ssm_head_dim * c.ssm_head_dim * sizeof(float), layer);
    } else {
      add(ContinuationPart::kKey, KvRowBytes(kv_dim, kv_codec_.k), 0, layer);
      add(ContinuationPart::kValue, KvRowBytes(kv_dim, kv_codec_.v), 0, layer);
      add(ContinuationPart::kPooledKeys, std::size_t{c.indexer_head_dim} * 2, 0,
          layer);
      add(ContinuationPart::kRawKeys, 0,
          std::size_t{raw_capacity_} * c.indexer_head_dim * sizeof(float),
          layer);
    }
  }
  if (c.ple_layer >= 0)
    add(ContinuationPart::kPleHistory, 0,
        std::size_t{c.PleConvHistory()} * c.HcDim() * sizeof(float));
  if (mtp) {
    add(ContinuationPart::kDraftKey,
        KvRowBytes(std::size_t{c.AttentionKvDim()}, kv_codec_.mtp_k), 0);
    add(ContinuationPart::kDraftValue,
        KvRowBytes(std::size_t{c.AttentionKvDim()}, kv_codec_.mtp_v), 0);
    add(ContinuationPart::kDraftPooledKeys, std::size_t{c.indexer_head_dim} * 2,
        0);
    add(ContinuationPart::kDraftRawKeys, 0,
        std::size_t{raw_capacity_} * c.indexer_head_dim * sizeof(float));
    add(ContinuationPart::kDraftResidual, 0,
        std::size_t{c.HcDim()} * sizeof(float));
    add(ContinuationPart::kKeptHidden, 0,
        std::size_t{kept_rows} * c.HcDim() * sizeof(float));
  }
  if (draft_window_bytes)
    add(ContinuationPart::kDraftWindow, 0, draft_window_bytes);
}

std::vector<cache::ComponentPosition> ContinuationLayout::Positions(
    std::uint32_t target, std::uint32_t draft, std::uint32_t blocks,
    std::uint32_t draft_blocks) const {
  if (target > context_ || draft > target || blocks > target / ratio_ ||
      draft_blocks > draft / ratio_ ||
      target - blocks * ratio_ > raw_capacity_ ||
      draft - draft_blocks * ratio_ > raw_capacity_ ||
      (!mtp_ && (draft || draft_blocks)))
    throw std::invalid_argument("invalid qwen4exp continuation frontier");
  std::vector<cache::ComponentPosition> positions;
  positions.reserve(components_.size());
  for (const auto& component : components_) {
    const bool draft_part = IsDraft(component.part);
    // Private state belongs to this target checkpoint, including the lagging
    // predictor's residual and raw ring. Its execution frontier is recorded
    // by the draft row components and private metadata.
    positions.push_back(
        {component.descriptor.id,
         component.descriptor.kind == cache::ComponentKind::kPrivateState
             ? target
         : IsPool(component.part) ? (draft_part ? draft_blocks : blocks)
                                  : (draft_part ? draft : target)});
  }
  return positions;
}

std::size_t ContinuationLayout::PrivateBytes() const noexcept {
  std::size_t bytes = 0;
  for (const auto& component : components_)
    bytes += component.descriptor.state_bytes;
  return bytes;
}
std::vector<ContinuationBackingClass> ContinuationLayout::BackingPlan(
    std::size_t ram, std::uint32_t concurrency) const {
  if (!concurrency || concurrency > kMaxDecodeSessions)
    throw std::invalid_argument("invalid continuation backing concurrency");
  // Private frontiers, rows and tails share the same committed pages. Fixed
  // per-component classes can exhaust private backing while rows remain free.
  // Contiguous page groups retain one payload owner and charge all slack.
  // Quantized KV chunks (136 KiB q8_0, 72 KiB q4_0) use 16 KiB pages to avoid
  // rounding slack on 64 KiB page boundaries.
  const std::size_t page = kv_codec_.IsDefaultF16() ? 65536U : 16384U;
  constexpr std::size_t per_block = 1024, header = 4096;
  const auto budget = ram > (4ULL << 20) ? (ram - (4ULL << 20)) / 10 * 9 : 0;
  if (budget <= header)
    return {};
  const auto blocks = (budget - header) / (page + per_block);
  if (!blocks)
    return {};
  return {{page, blocks, header + blocks * per_block}};
}

std::size_t ContinuationLayout::RowBytes(std::uint32_t target,
                                         std::uint32_t draft,
                                         std::uint32_t blocks,
                                         std::uint32_t draft_blocks) const {
  const auto positions = Positions(target, draft, blocks, draft_blocks);
  std::size_t bytes = 0;
  for (std::size_t i = 0; i < components_.size(); ++i)
    bytes += components_[i].descriptor.row_bytes * positions[i].valid_rows;
  return bytes;
}
}  // namespace gufo::models::qwen4exp
