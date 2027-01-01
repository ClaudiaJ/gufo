// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>

#include <cstdint>

namespace gufo::models::nemochonk::hipk {

/// RMSNorm [rows, 6144] F32 -> BF16 (uint16) using norm_e [6144] F32.
void EngramRmsNormBf16(hipStream_t stream, const float* e_fp32,
                       const float* norm_e, std::uint16_t* e_bf16, int rows,
                       float eps);

/// Project e_bf16 [rows, 6144] x w_bf16 [3072, 6144]^T -> out_f32 [rows, 3072].
/// Uses wave32 warp-reduced GEMV for rows <= 8, hipblasGemmEx for rows > 8.
void EngramProjectBf16(hipStream_t stream, hipblasHandle_t blas,
                       const std::uint16_t* e_bf16, const std::uint16_t* w_bf16,
                       float* out_f32, int rows);

/// Optional Layer-1 HcRead refresh parameters when Block(0) already ran fused
/// HcWrite2Read (`sc.hc_read_ready == true`). When `hc_attn_read != nullptr`,
/// EngramGateInjectS2 refreshes `xa` (and `xs` if `hc_moe_read != nullptr`)
/// strictly on rows where `g > 0`, leaving inactive rows (including 100% of
/// SHUFFLED_HASH) bit-exact with the unpatched Base path.
struct HcReadRefresh {
  const float* hc_attn_read{nullptr};
  const float* attn_norm{nullptr};
  float* xa{nullptr};
  const float* hc_moe_read{nullptr};
  const float* pre_exp_norm{nullptr};
  float* xs{nullptr};
  float rms_eps{1e-5f};
  int ldo{3072};
  bool xa_f16{false};
};

/// Compute V3 sparse gate on stream s2 and inject (alpha * gamma * g) * v
/// strictly into streams[(r * 3 + 2) * 3072 + i], leaving s0 and s1 untouched.
/// If `refresh != nullptr && refresh->hc_attn_read != nullptr`, refreshes
/// Layer-1 HcRead outputs (`xa`/`xs`) in-place only for active rows (`g > 0`).
void EngramGateInjectS2(hipStream_t stream, float* streams, const float* k_f32,
                        const float* v_f32, const float* valid,
                        const float* norm_h, const float* norm_k, float eps,
                        float gate_bias, float tau, float gamma, float alpha,
                        int rows, unsigned int* active_count_dev = nullptr,
                        const HcReadRefresh* refresh = nullptr);

}  // namespace gufo::models::nemochonk::hipk
