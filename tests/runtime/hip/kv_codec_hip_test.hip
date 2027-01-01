// GPU-vs-Host byte-exactness test for `src/runtime/hip/kv_codec_device.hpp`
// against `src/runtime/quant/kv_codec/codec.hpp` (`q8_0` and `q4_0`).
#include <hip/hip_runtime.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <vector>

#include "src/runtime/hip/kv_codec_device.hpp"
#include "src/runtime/quant/kv_codec/codec.hpp"

namespace {

using gufo::hip::kv_codec::DeviceBlockQ4_0;
using gufo::hip::kv_codec::DeviceBlockQ8_0;
using gufo::quant::kv_codec::DecodeRow;
using gufo::quant::kv_codec::EncodeRow;
using gufo::quant::kv_codec::RowBytes;
using gufo::quant::kv_codec::RowCodec;

#define CHECK_HIP(call)                                               \
  do {                                                                \
    const hipError_t err__ = (call);                                  \
    if (err__ != hipSuccess) {                                        \
      std::cerr << "HIP error: " << hipGetErrorString(err__) << "\n"; \
      std::exit(1);                                                   \
    }                                                                 \
  } while (0)

__global__ void StoreAndLoadQ8Kernel(const float* input, std::uint8_t* blocks,
                                     float* decoded, std::uint32_t num_blocks) {
  const std::uint32_t bid = blockIdx.x;
  if (bid >= num_blocks) {
    return;
  }
  const int lane = static_cast<int>(threadIdx.x);
  auto* dst = reinterpret_cast<DeviceBlockQ8_0*>(blocks) + bid;
  gufo::hip::kv_codec::StoreBlockQ8Wave32(input[bid * 32U + lane], lane, dst);
  __syncthreads();
  if (lane < 4) {
    const std::uint32_t off = static_cast<std::uint32_t>(lane) * 8U;
    const uint4 packed = gufo::hip::kv_codec::DequantizeQ8Group8(dst, off);
    __half vals[8];
    __builtin_memcpy(vals, &packed, sizeof(vals));
    for (std::uint32_t i = 0; i < 8; ++i) {
      decoded[bid * 32U + off + i] = __half2float(vals[i]);
    }
  }
}

__global__ void StoreAndLoadQ4Kernel(const float* input, std::uint8_t* blocks,
                                     float* decoded, std::uint32_t num_blocks) {
  const std::uint32_t bid = blockIdx.x;
  if (bid >= num_blocks) {
    return;
  }
  const int lane = static_cast<int>(threadIdx.x);
  auto* dst = reinterpret_cast<DeviceBlockQ4_0*>(blocks) + bid;
  gufo::hip::kv_codec::StoreBlockQ4Wave32(input[bid * 32U + lane], lane, dst);
  __syncthreads();
  if (lane < 4) {
    const std::uint32_t off = static_cast<std::uint32_t>(lane) * 8U;
    const uint4 packed = gufo::hip::kv_codec::DequantizeQ4Group8(dst, off);
    __half vals[8];
    __builtin_memcpy(vals, &packed, sizeof(vals));
    for (std::uint32_t i = 0; i < 8; ++i) {
      decoded[bid * 32U + off + i] = __half2float(vals[i]);
    }
  }
}

std::vector<float> BuildEdgeCaseRows() {
  // 16 blocks = 512 elements covering zeros, ties (+/-0.5, +/-1.5, +/-126.5),
  // negative dominant values, equal-magnitude sign ties, subnormals, and
  // pseudo-random K/V distributions across multiple exponent ranges.
  constexpr std::size_t kBlocks = 16;
  std::vector<float> x(kBlocks * 32, 0.0F);
  // Block 0: all zeros (including -0.0)
  x[5] = -0.0F;
  // Block 1: exact q8_0 ties (0.5, -0.5, 1.5, -1.5, 126.5, -126.5, max=127)
  x[32 + 0] = 127.0F;
  x[32 + 1] = 0.5F;
  x[32 + 2] = -0.5F;
  x[32 + 3] = 1.5F;
  x[32 + 4] = -1.5F;
  x[32 + 5] = 2.5F;
  x[32 + 6] = -2.5F;
  x[32 + 7] = 126.5F;
  x[32 + 8] = -126.5F;
  // Block 2: negative dominant + opposite-sign tie for q4_0 signed_max
  x[64 + 0] = -4.0F;
  x[64 + 1] = 4.0F;
  x[64 + 2] = -2.25F;
  x[64 + 3] = 3.75F;
  // Block 3: positive dominant + later equal negative tie
  x[96 + 0] = 3.0F;
  x[96 + 17] = -3.0F;
  x[96 + 4] = -1.5F;
  x[96 + 20] = 0.375F;
  // Block 4: tiny subnormal-scale values
  for (std::size_t i = 0; i < 32; ++i) {
    x[128 + i] = static_cast<float>(static_cast<int>(i) - 16) * 1.0e-5F;
  }
  // Blocks 5..15: deterministic mixed-exponent values
  std::uint64_t state = 0x9E3779B97F4A7C15ULL;
  auto next_u32 = [&]() -> std::uint32_t {
    state ^= state >> 12;
    state ^= state << 25;
    state ^= state >> 27;
    return static_cast<std::uint32_t>((state * 0x2545F4914F6CDD1DULL) >> 32);
  };
  for (std::size_t b = 5; b < kBlocks; ++b) {
    const float mag = std::ldexp(1.0F, static_cast<int>(b) - 8);
    for (std::size_t i = 0; i < 32; ++i) {
      const float u =
          (static_cast<float>(next_u32()) / 4294967295.0F) * 2.0F - 1.0F;
      x[b * 32 + i] = u * mag;
    }
  }
  return x;
}

void VerifyCodec(RowCodec codec, const std::vector<float>& input) {
  const std::uint32_t num_blocks =
      static_cast<std::uint32_t>(input.size() / 32);
  const std::size_t row_bytes = RowBytes(input.size(), codec);

  std::vector<std::byte> host_encoded(row_bytes);
  std::vector<float> host_decoded(input.size(), 0.0F);
  EncodeRow(input, codec, host_encoded);
  DecodeRow(host_encoded, codec, host_decoded);

  float* d_in = nullptr;
  std::uint8_t* d_blocks = nullptr;
  float* d_dec = nullptr;
  CHECK_HIP(hipMalloc(&d_in, input.size() * sizeof(float)));
  CHECK_HIP(hipMalloc(&d_blocks, row_bytes));
  CHECK_HIP(hipMalloc(&d_dec, input.size() * sizeof(float)));
  CHECK_HIP(hipMemcpy(d_in, input.data(), input.size() * sizeof(float),
                      hipMemcpyHostToDevice));
  CHECK_HIP(hipMemset(d_blocks, 0xA5, row_bytes));

  if (codec == RowCodec::kQ8_0) {
    StoreAndLoadQ8Kernel<<<num_blocks, 32>>>(d_in, d_blocks, d_dec, num_blocks);
  } else {
    StoreAndLoadQ4Kernel<<<num_blocks, 32>>>(d_in, d_blocks, d_dec, num_blocks);
  }
  CHECK_HIP(hipDeviceSynchronize());

  std::vector<std::byte> gpu_encoded(row_bytes);
  std::vector<float> gpu_decoded(input.size(), 0.0F);
  CHECK_HIP(hipMemcpy(gpu_encoded.data(), d_blocks, row_bytes,
                      hipMemcpyDeviceToHost));
  CHECK_HIP(hipMemcpy(gpu_decoded.data(), d_dec, input.size() * sizeof(float),
                      hipMemcpyDeviceToHost));
  CHECK_HIP(hipFree(d_in));
  CHECK_HIP(hipFree(d_blocks));
  CHECK_HIP(hipFree(d_dec));

  std::size_t byte_mismatches = 0;
  for (std::size_t i = 0; i < row_bytes; ++i) {
    if (gpu_encoded[i] != host_encoded[i]) {
      if (byte_mismatches < 8) {
        std::fprintf(stderr, "byte mismatch at %zu: gpu=0x%02x host=0x%02x\n",
                     i, std::to_integer<unsigned>(gpu_encoded[i]),
                     std::to_integer<unsigned>(host_encoded[i]));
      }
      ++byte_mismatches;
    }
  }
  float max_abs_diff = 0.0F;
  for (std::size_t i = 0; i < input.size(); ++i) {
    max_abs_diff =
        std::max(max_abs_diff, std::fabs(gpu_decoded[i] - host_decoded[i]));
  }
  const char* name = codec == RowCodec::kQ8_0 ? "q8_0" : "q4_0";
  if (byte_mismatches != 0 || max_abs_diff != 0.0F) {
    std::cerr << "FAIL [" << name << "]: byte_mismatches=" << byte_mismatches
              << " max_abs_diff=" << max_abs_diff << "\n";
    std::exit(1);
  }
  std::cout << "[PASS] kv_codec_hip_test [" << name << "]: " << num_blocks
            << " blocks (" << row_bytes
            << " bytes), byte_mismatches=0, max_abs_diff=0.0\n";
}

void VerifyExtremeDeviceGuards() {
  // 1. q8_0 near kMaxFiniteHalf (65504.0F): scale must cap at 515.5h so
  //    reconstructed 127 * scale = 65468.5 stays finite (never +inf/NaN).
  {
    std::vector<float> input(32, 0.0F);
    input[0] = 65504.0F;
    input[1] = -65504.0F;
    input[2] = 65502.0F;
    input[3] = 32768.0F;
    float* d_in = nullptr;
    std::uint8_t* d_blocks = nullptr;
    float* d_dec = nullptr;
    CHECK_HIP(hipMalloc(&d_in, 32 * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_blocks, sizeof(DeviceBlockQ8_0)));
    CHECK_HIP(hipMalloc(&d_dec, 32 * sizeof(float)));
    CHECK_HIP(hipMemcpy(d_in, input.data(), 32 * sizeof(float),
                        hipMemcpyHostToDevice));
    StoreAndLoadQ8Kernel<<<1, 32>>>(d_in, d_blocks, d_dec, 1);
    CHECK_HIP(hipDeviceSynchronize());
    std::vector<float> dec(32, 0.0F);
    CHECK_HIP(hipMemcpy(dec.data(), d_dec, 32 * sizeof(float),
                        hipMemcpyDeviceToHost));
    CHECK_HIP(hipFree(d_in));
    CHECK_HIP(hipFree(d_blocks));
    CHECK_HIP(hipFree(d_dec));
    for (std::size_t i = 0; i < 32; ++i) {
      if (!std::isfinite(dec[i])) {
        std::cerr << "FAIL [q8_0 extreme]: non-finite decoded value at " << i
                  << "\n";
        std::exit(1);
      }
    }
    if (dec[0] < 65000.0F || dec[1] > -65000.0F) {
      std::cerr << "FAIL [q8_0 extreme]: unexpected magnitude " << dec[0]
                << ", " << dec[1] << "\n";
      std::exit(1);
    }
    std::cout << "[PASS] kv_codec_hip_test [q8_0 extreme 65504]: finite ("
              << dec[0] << ")\n";
  }

  // 2. q4_0 subnormal (1e-40F): inv = 1/d overflows to inf, must clamp to
  //    finite zero block rather than producing NaN.
  {
    std::vector<float> input(32, 0.0F);
    input[0] = 1.0e-40F;
    input[7] = -1.0e-40F;
    float* d_in = nullptr;
    std::uint8_t* d_blocks = nullptr;
    float* d_dec = nullptr;
    CHECK_HIP(hipMalloc(&d_in, 32 * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_blocks, sizeof(DeviceBlockQ4_0)));
    CHECK_HIP(hipMalloc(&d_dec, 32 * sizeof(float)));
    CHECK_HIP(hipMemcpy(d_in, input.data(), 32 * sizeof(float),
                        hipMemcpyHostToDevice));
    StoreAndLoadQ4Kernel<<<1, 32>>>(d_in, d_blocks, d_dec, 1);
    CHECK_HIP(hipDeviceSynchronize());
    std::vector<float> dec(32, 0.0F);
    CHECK_HIP(hipMemcpy(dec.data(), d_dec, 32 * sizeof(float),
                        hipMemcpyDeviceToHost));
    CHECK_HIP(hipFree(d_in));
    CHECK_HIP(hipFree(d_blocks));
    CHECK_HIP(hipFree(d_dec));
    for (std::size_t i = 0; i < 32; ++i) {
      if (!std::isfinite(dec[i]) || dec[i] != 0.0F) {
        std::cerr << "FAIL [q4_0 subnormal]: expected finite 0.0 at " << i
                  << ", got " << dec[i] << "\n";
        std::exit(1);
      }
    }
    std::cout << "[PASS] kv_codec_hip_test [q4_0 subnormal 1e-40]: finite 0\n";
  }
}

}  // namespace

int main() {
  const auto input = BuildEdgeCaseRows();
  VerifyCodec(RowCodec::kQ8_0, input);
  VerifyCodec(RowCodec::kQ4_0, input);
  VerifyExtremeDeviceGuards();
  std::cout << "kv_codec_hip_test: ALL PASSED\n";
  return 0;
}
