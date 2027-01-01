// Shared wave32 HIP device quantize/dequantize helpers for q8_0 and q4_0 KV
// cache rows.
//
// Byte-for-byte compatible with the portable host reference in
// `src/runtime/quant/kv_codec/` (`BlockQ8_0`: 34 B/32 elems; `BlockQ4_0`:
// 18 B/32 elems). Designed to be shared across `nemochonk_nano`,
// `qwen4_35b_a3b`, and future models supporting symmetric (`q8_0`, `q4_0`) or
// asymmetric (`q8_0` K / `q4_0` V) KV cache storage.
#ifndef GUFO_RUNTIME_HIP_KV_CODEC_DEVICE_HPP_
#define GUFO_RUNTIME_HIP_KV_CODEC_DEVICE_HPP_

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <hip/hip_vector_types.h>

#include <cstddef>
#include <cstdint>

#include "src/runtime/quant/kv_codec/codec.hpp"

namespace gufo::hip::kv_codec {

/// Largest finite binary16 value.
inline constexpr float kMaxFiniteHalf = 65504.0F;

/// Largest q8_0 block absmax whose rounded binary16 scale (`515.5h`) keeps
/// `127 * scale <= kMaxFiniteHalf` (`127 * 515.5 = 65468.5`). Capping at
/// `65504.0F` instead would round `65504 / 127 = 515.78` up to `516.0h`,
/// overflowing `127 * 516 = 65532` to `+inf` on binary16 decode.
inline constexpr float kMaxQ8Absmax = 515.5F * 127.0F;

/// Device mirror of `gufo::quant::kv_codec::BlockQ8_0` (34 bytes).
struct DeviceBlockQ8_0 {
  __half scale;
  std::int8_t values[32];
};
static_assert(sizeof(DeviceBlockQ8_0) == sizeof(quant::kv_codec::BlockQ8_0));

/// Device mirror of `gufo::quant::kv_codec::BlockQ4_0` (18 bytes).
struct DeviceBlockQ4_0 {
  __half scale;
  std::uint8_t values[16];
};
static_assert(sizeof(DeviceBlockQ4_0) == sizeof(quant::kv_codec::BlockQ4_0));

[[nodiscard]] constexpr std::size_t Q8RowBytes(
    std::uint32_t elements) noexcept {
  return static_cast<std::size_t>(elements / 32U) * sizeof(DeviceBlockQ8_0);
}

[[nodiscard]] constexpr std::size_t Q4RowBytes(
    std::uint32_t elements) noexcept {
  return static_cast<std::size_t>(elements / 32U) * sizeof(DeviceBlockQ4_0);
}

[[nodiscard]] constexpr std::size_t RowBytesForCodec(
    std::uint32_t elements, quant::kv_codec::RowCodec codec) noexcept {
  switch (codec) {
    case quant::kv_codec::RowCodec::kF16:
      return static_cast<std::size_t>(elements) * sizeof(__half);
    case quant::kv_codec::RowCodec::kQ8_0:
      return Q8RowBytes(elements);
    case quant::kv_codec::RowCodec::kQ4_0:
      return Q4RowBytes(elements);
  }
  return static_cast<std::size_t>(elements) * sizeof(__half);
}

/// Computes the unrounded binary32 q8_0 scale for a block with absmax `amax`.
[[nodiscard]] __host__ __device__ inline float Q8Scale(float amax) noexcept {
  const float capped = amax < kMaxQ8Absmax ? amax : kMaxQ8Absmax;
#if defined(__HIP_DEVICE_COMPILE__)
  return __fdiv_rn(capped, 127.0F);
#else
  return capped / 127.0F;
#endif
}

/// Canonical ggml q8_0 rounding: ties away from zero, matching `std::roundf`
/// (not hardware float-to-int round-to-nearest-even).
[[nodiscard]] __host__ __device__ inline std::int8_t Q8Code(
    float value, float scale) noexcept {
  if (scale == 0.0F || !(value == value) || !(scale == scale)) {
    return 0;
  }
#if defined(__HIP_DEVICE_COMPILE__)
  float scaled = __fdiv_rn(value, scale);
#else
  float scaled = value / scale;
#endif
  if (scaled > 127.0F) {
    scaled = 127.0F;
  } else if (scaled < -127.0F) {
    scaled = -127.0F;
  }
  const float truncated = truncf(scaled);
  const float fraction = scaled - truncated;
  int code = static_cast<int>(truncated);
  if (fraction >= 0.5F) {
    code += 1;
  } else if (fraction <= -0.5F) {
    code -= 1;
  }
  if (code > 127) {
    return 127;
  }
  if (code < -127) {
    return -127;
  }
  return static_cast<std::int8_t>(code);
}

/// Canonical ggml q4_0 nibble code (`0..15`, zero maps to `8`) using separate
/// IEEE-754 float32 multiply and add (preventing FMA contraction so device
/// bytes match the portable host codec bit-for-bit).
[[nodiscard]] __host__ __device__ inline std::uint8_t Q4Code(
    float value, float inv_scale) noexcept {
  if (inv_scale == 0.0F) {
    return 8U;
  }
#if defined(__HIP_DEVICE_COMPILE__)
  const float prod = __fmul_rn(value, inv_scale);
  const float shifted = __fadd_rn(prod, 8.5F);
#else
  volatile float prod_v = value * inv_scale;
  volatile float shifted_v = prod_v + 8.5F;
  const float shifted = shifted_v;
#endif
  const float clamped =
      shifted < 0.0F ? 0.0F : (shifted > 15.0F ? 15.0F : shifted);
  return static_cast<std::uint8_t>(clamped);
}

/// Reconstructs 8 elements starting at `offset` (multiple of 8) from one q8_0
/// block into 8 packed binary16 halves (`uint4`), rounding each product through
/// binary16 to match `DecodeRow`.
[[nodiscard]] __host__ __device__ inline uint4 DequantizeQ8Group8(
    const DeviceBlockQ8_0* block, std::uint32_t offset) noexcept {
  const float scale = __half2float(block->scale);
  __half out[8];
#pragma unroll
  for (std::uint32_t i = 0; i < 8; ++i) {
    out[i] =
        __float2half(static_cast<float>(block->values[offset + i]) * scale);
  }
  uint4 packed;
  __builtin_memcpy(&packed, out, sizeof(packed));
  return packed;
}

/// Reconstructs 8 elements starting at `offset` (`0, 8, 16, or 24`) from one
/// q4_0 block into 8 packed binary16 halves (`uint4`).
[[nodiscard]] __host__ __device__ inline uint4 DequantizeQ4Group8(
    const DeviceBlockQ4_0* block, std::uint32_t offset) noexcept {
  const float scale = __half2float(block->scale);
  const bool high_half = offset >= 16U;
  const std::uint32_t byte_base = high_half ? (offset - 16U) : offset;
  const std::uint32_t shift = high_half ? 4U : 0U;
  __half out[8];
#pragma unroll
  for (std::uint32_t i = 0; i < 8; ++i) {
    const std::uint32_t nibble =
        (static_cast<std::uint32_t>(block->values[byte_base + i]) >> shift) &
        0xFU;
    const int signed_code = static_cast<int>(nibble) - 8;
    out[i] = __float2half(static_cast<float>(signed_code) * scale);
  }
  uint4 packed;
  __builtin_memcpy(&packed, out, sizeof(packed));
  return packed;
}

/// Reconstructs one element at `offset` (`0..31`) from a q8_0 block as
/// binary16.
[[nodiscard]] __host__ __device__ inline __half DequantizeQ8Single(
    const DeviceBlockQ8_0* block, std::uint32_t offset) noexcept {
  return __float2half(static_cast<float>(block->values[offset]) *
                      __half2float(block->scale));
}

/// Reconstructs one element at `offset` (`0..31`) from a q4_0 block as
/// binary16.
[[nodiscard]] __host__ __device__ inline __half DequantizeQ4Single(
    const DeviceBlockQ4_0* block, std::uint32_t offset) noexcept {
  const bool high_half = offset >= 16U;
  const std::uint32_t byte_idx = high_half ? (offset - 16U) : offset;
  const std::uint32_t shift = high_half ? 4U : 0U;
  const std::uint32_t nibble =
      (static_cast<std::uint32_t>(block->values[byte_idx]) >> shift) & 0xFU;
  return __float2half(static_cast<float>(static_cast<int>(nibble) - 8) *
                      __half2float(block->scale));
}

/// Reconstructs 8 packed binary16 elements at `(row, elem_offset)` (where
/// `elem_offset` is a multiple of 8 and `head_dim` is a multiple of 32).
template<quant::kv_codec::RowCodec Codec>
[[nodiscard]] __host__ __device__ inline uint4 DequantizeGroup8(
    const void* base, std::size_t row, std::uint32_t head_dim,
    std::uint32_t elem_offset) noexcept {
  if constexpr (Codec == quant::kv_codec::RowCodec::kF16) {
    const auto* p =
        static_cast<const __half*>(base) + row * head_dim + elem_offset;
    return *reinterpret_cast<const uint4*>(p);
  } else if constexpr (Codec == quant::kv_codec::RowCodec::kQ8_0) {
    const std::size_t blocks_per_row = head_dim / 32U;
    const auto* blk = static_cast<const DeviceBlockQ8_0*>(base) +
                      row * blocks_per_row + (elem_offset / 32U);
    return DequantizeQ8Group8(blk, elem_offset & 31U);
  } else {
    const std::size_t blocks_per_row = head_dim / 32U;
    const auto* blk = static_cast<const DeviceBlockQ4_0*>(base) +
                      row * blocks_per_row + (elem_offset / 32U);
    return DequantizeQ4Group8(blk, elem_offset & 31U);
  }
}

/// Reconstructs one binary16 element at `(row, elem)` (`head_dim` a multiple
/// of 32).
template<quant::kv_codec::RowCodec Codec>
[[nodiscard]] __host__ __device__ inline __half DequantizeSingle(
    const void* base, std::size_t row, std::uint32_t head_dim,
    std::uint32_t elem) noexcept {
  if constexpr (Codec == quant::kv_codec::RowCodec::kF16) {
    return static_cast<const __half*>(base)[row * head_dim + elem];
  } else if constexpr (Codec == quant::kv_codec::RowCodec::kQ8_0) {
    const std::size_t blocks_per_row = head_dim / 32U;
    const auto* blk = static_cast<const DeviceBlockQ8_0*>(base) +
                      row * blocks_per_row + (elem / 32U);
    return DequantizeQ8Single(blk, elem & 31U);
  } else {
    const std::size_t blocks_per_row = head_dim / 32U;
    const auto* blk = static_cast<const DeviceBlockQ4_0*>(base) +
                      row * blocks_per_row + (elem / 32U);
    return DequantizeQ4Single(blk, elem & 31U);
  }
}

#if defined(__HIPCC__)

/// Wave32 absmax reduction across all 32 lanes.
/// Precondition: all 32 lanes of the hardware wave32 must be active.
[[nodiscard]] __device__ inline float Wave32MaxAbs(float value) noexcept {
  float a = fabsf(value);
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    a = fmaxf(a, __shfl_xor(a, offset, 32));
  }
  return a;
}

/// Wave32 signed-max reduction for q4_0 matching host sequential tie-breaking
/// (`std::abs(x[i]) > amax`, so the lowest lane achieving the maximum magnitude
/// wins ties deterministically).
/// Precondition: all 32 lanes of the hardware wave32 must be active and
/// `lane == static_cast<int>(__lane_id() & 31U)`.
[[nodiscard]] __device__ inline float Wave32SignedMaxFirst(float value,
                                                           int lane) noexcept {
  float best_val = value;
  float best_abs = fabsf(value);
  int best_lane = lane;
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    const float other_val = __shfl_xor(best_val, offset, 32);
    const float other_abs = __shfl_xor(best_abs, offset, 32);
    const int other_lane = __shfl_xor(best_lane, offset, 32);
    if (other_abs > best_abs ||
        (other_abs == best_abs && other_lane < best_lane)) {
      best_val = other_val;
      best_abs = other_abs;
      best_lane = other_lane;
    }
  }
  return best_val;
}

/// Stores one 32-element q8_0 block cooperatively from one full active wave32
/// (`lane == static_cast<int>(__lane_id() & 31U)` holds `val`).
__device__ inline void StoreBlockQ8Wave32(float val, int lane,
                                          DeviceBlockQ8_0* dst) noexcept {
  const float amax = Wave32MaxAbs(val);
  const float d = Q8Scale(amax);
  if (lane == 0) {
    dst->scale = (d == 0.0F) ? __float2half(0.0F) : __float2half(d);
  }
  dst->values[lane] = Q8Code(val, d);
}

/// Stores one 32-element q4_0 block cooperatively from one full active wave32
/// (`lane == static_cast<int>(__lane_id() & 31U)` holds `val`).
__device__ inline void StoreBlockQ4Wave32(float val, int lane,
                                          DeviceBlockQ4_0* dst) noexcept {
  const float signed_max = Wave32SignedMaxFirst(val, lane);
  const float capped_abs = fminf(fabsf(signed_max), kMaxFiniteHalf);
  const float capped_signed = copysignf(capped_abs, signed_max);
#if defined(__HIP_DEVICE_COMPILE__)
  float d = __fdiv_rn(capped_signed, -8.0F);
  float inv = (d == 0.0F) ? 0.0F : __fdiv_rn(1.0F, d);
#else
  float d = capped_signed / -8.0F;
  float inv = (d == 0.0F) ? 0.0F : (1.0F / d);
#endif
  if (!isfinite(inv)) {
    d = 0.0F;
    inv = 0.0F;
  }
  const std::uint8_t my_code = Q4Code(val, inv);
  const std::uint32_t high_code =
      static_cast<std::uint32_t>(__shfl_xor(static_cast<int>(my_code), 16, 32));
  if (lane == 0) {
    dst->scale = (d == 0.0F) ? __float2half(0.0F) : __float2half(d);
  }
  if (lane < 16) {
    dst->values[lane] =
        static_cast<std::uint8_t>((static_cast<std::uint32_t>(my_code) & 0xFU) |
                                  ((high_code & 0xFU) << 4U));
  }
}

#endif  // defined(__HIPCC__)

}  // namespace gufo::hip::kv_codec

#endif  // GUFO_RUNTIME_HIP_KV_CODEC_DEVICE_HPP_
