// SPDX-License-Identifier: Apache-2.0
#include <hip/hip_fp16.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "src/models/nemochonk_nano/hip/nemochonk_engram.hpp"

namespace gufo::models::nemochonk::hipk {
namespace {

constexpr int kDE = 6144;
constexpr int kDM = 3072;
constexpr int kStreams = 3;

__device__ __forceinline__ float Bf16ToF32Dev(std::uint16_t u) {
  return __uint_as_float(static_cast<unsigned int>(u) << 16);
}

__device__ __forceinline__ std::uint16_t F32ToBf16Dev(float x) {
  unsigned int u = __float_as_uint(x);
  if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) {
    return static_cast<std::uint16_t>((u >> 16) | 0x0040u);
  }
  u += 0x7FFFu + ((u >> 16) & 1u);
  return static_cast<std::uint16_t>(u >> 16);
}

__device__ __forceinline__ float WarpReduceSum(float val) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    val += __shfl_xor(val, offset);
  }
  return val;
}

__global__ __launch_bounds__(256) void EngramRmsNormBf16Kernel(
    const float* __restrict__ e_fp32, const float* __restrict__ norm_e,
    std::uint16_t* __restrict__ e_bf16, float eps) {
  const int r = blockIdx.x;
  const int tid = threadIdx.x;
  const float* src = e_fp32 + static_cast<std::size_t>(r) * kDE;
  std::uint16_t* dst = e_bf16 + static_cast<std::size_t>(r) * kDE;

  float ss = 0.0f;
  for (int i = tid; i < kDE; i += blockDim.x) {
    const float x = src[i];
    ss += x * x;
  }
  ss = WarpReduceSum(ss);
  __shared__ float warp_sums[8];
  const int wid = tid >> 5;
  const int lane = tid & 31;
  if (lane == 0)
    warp_sums[wid] = ss;
  __syncthreads();
  float total = (tid < 8) ? warp_sums[tid] : 0.0f;
  if (wid == 0)
    total = WarpReduceSum(total);
  __shared__ float inv_rms;
  if (tid == 0)
    inv_rms = rsqrtf(total / static_cast<float>(kDE) + eps);
  __syncthreads();

  for (int i = tid; i < kDE; i += blockDim.x) {
    dst[i] = F32ToBf16Dev(src[i] * inv_rms * norm_e[i]);
  }
}

// One wave32 per output row n; block has 4 waves (128 threads).
__global__ __launch_bounds__(128) void EngramGemvBf16Kernel(
    const std::uint16_t* __restrict__ e_bf16,
    const std::uint16_t* __restrict__ w_bf16, float* __restrict__ out_f32) {
  const int r = blockIdx.y;
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int n = blockIdx.x * 4 + wid;
  if (n >= kDM)
    return;

  const std::uint16_t* x = e_bf16 + static_cast<std::size_t>(r) * kDE;
  const std::uint16_t* w = w_bf16 + static_cast<std::size_t>(n) * kDE;
  float acc = 0.0f;
  for (int k = lane * 2; k < kDE; k += 64) {
    const std::uint32_t xv = *reinterpret_cast<const std::uint32_t*>(x + k);
    const std::uint32_t wv = *reinterpret_cast<const std::uint32_t*>(w + k);
    acc += Bf16ToF32Dev(static_cast<std::uint16_t>(xv & 0xFFFFu)) *
           Bf16ToF32Dev(static_cast<std::uint16_t>(wv & 0xFFFFu));
    acc += Bf16ToF32Dev(static_cast<std::uint16_t>(xv >> 16)) *
           Bf16ToF32Dev(static_cast<std::uint16_t>(wv >> 16));
  }
  acc = WarpReduceSum(acc);
  if (lane == 0) {
    out_f32[static_cast<std::size_t>(r) * kDM + n] = acc;
  }
}

__device__ __forceinline__ void EngramHcStore(float* out, bool f16, int i,
                                              float v) {
  if (f16)
    reinterpret_cast<_Float16*>(out)[i] = static_cast<_Float16>(v);
  else
    out[i] = v;
}

__device__ __forceinline__ float* EngramHcRow(float* out, bool f16, int t,
                                              int ldo) {
  const std::size_t at = static_cast<std::size_t>(t) * ldo;
  return f16 ? reinterpret_cast<float*>(reinterpret_cast<_Float16*>(out) + at)
             : out + at;
}

__device__ __forceinline__ void EngramHcReadOne(const float* s, const float* r,
                                                const float* norm, float* out,
                                                float eps, float* red,
                                                bool f16) {
  constexpr int kPerThread = kDM / 256;
  float v[kPerThread];
  float ss = 0.0f;
  const float r0 = r[0], r1 = r[1], r2 = r[2];
#pragma unroll
  for (int j = 0; j < kPerThread; ++j) {
    const int i = threadIdx.x + j * 256;
    float a = r0 * s[i];
    a = fmaf(r1, s[kDM + i], a);
    a = fmaf(r2, s[2 * kDM + i], a);
    v[j] = a;
    ss = fmaf(a, a, ss);
  }
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  ss = WarpReduceSum(ss);
  __syncthreads();
  if (lane == 0)
    red[wid] = ss;
  __syncthreads();
  float total = (lane < 8) ? red[lane] : 0.0f;
  total = WarpReduceSum(total);
  __syncthreads();
  const float scale = 1.0f / sqrtf(total / static_cast<float>(kDM) + eps);
#pragma unroll
  for (int j = 0; j < kPerThread; ++j) {
    const int i = threadIdx.x + j * 256;
    EngramHcStore(out, f16, i, (v[j] * scale) * norm[i]);
  }
}

__global__ __launch_bounds__(256) void EngramGateInjectS2Kernel(
    float* __restrict__ streams, const float* __restrict__ k_f32,
    const float* __restrict__ v_f32, const float* __restrict__ valid,
    const float* __restrict__ norm_h, const float* __restrict__ norm_k,
    float eps, float gate_bias, float tau, float gamma, float alpha,
    unsigned int* __restrict__ active_count_dev,
    const float* __restrict__ hc_attn_read, const float* __restrict__ attn_norm,
    float* __restrict__ xa, const float* __restrict__ hc_moe_read,
    const float* __restrict__ pre_exp_norm, float* __restrict__ xs,
    float hc_rms_eps, int hc_ldo, int hc_xa_f16) {
  const int r = blockIdx.x;
  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;

  // Strictly target stream s2 inside the 3-stream mHC layout.
  float* row_streams = streams + static_cast<std::size_t>(r) * kStreams * kDM;
  float* s2 = row_streams + 2 * kDM;
  const float* kr = k_f32 + static_cast<std::size_t>(r) * kDM;
  const float* vr = v_f32 + static_cast<std::size_t>(r) * kDM;

  float ssh = 0.0f;
  float ssk = 0.0f;
  for (int i = tid; i < kDM; i += blockDim.x) {
    const float hv = s2[i];
    const float kv = kr[i];
    ssh += hv * hv;
    ssk += kv * kv;
  }
  ssh = WarpReduceSum(ssh);
  ssk = WarpReduceSum(ssk);
  __shared__ float w_h[8], w_k[8];
  if (lane == 0) {
    w_h[wid] = ssh;
    w_k[wid] = ssk;
  }
  __syncthreads();
  float th = (tid < 8) ? w_h[tid] : 0.0f;
  float tk = (tid < 8) ? w_k[tid] : 0.0f;
  if (wid == 0) {
    th = WarpReduceSum(th);
    tk = WarpReduceSum(tk);
  }
  __shared__ float inv_h, inv_k;
  if (tid == 0) {
    inv_h = rsqrtf(th / static_cast<float>(kDM) + eps);
    inv_k = rsqrtf(tk / static_cast<float>(kDM) + eps);
  }
  __syncthreads();

  float dot = 0.0f;
  for (int i = tid; i < kDM; i += blockDim.x) {
    const float hn = s2[i] * inv_h * norm_h[i];
    const float kn = kr[i] * inv_k * norm_k[i];
    dot += hn * kn;
  }
  dot = WarpReduceSum(dot);
  __shared__ float w_d[8];
  if (lane == 0)
    w_d[wid] = dot;
  __syncthreads();
  float td = (tid < 8) ? w_d[tid] : 0.0f;
  if (wid == 0)
    td = WarpReduceSum(td);
  __shared__ float scale;
  if (tid == 0) {
    const float z = td / sqrtf(static_cast<float>(kDM)) + gate_bias;
    const float zc = fminf(fmaxf(z, -88.0f), 88.0f);
    const float g_raw = 1.0f / (1.0f + expf(-zc));
    const float g = (g_raw >= tau ? g_raw : 0.0f) * valid[r];
    if (active_count_dev && g > 0.0f)
      atomicAdd(active_count_dev, 1u);
    scale = alpha * gamma * g;
  }
  __syncthreads();

  const float sc = scale;
  if (sc == 0.0f)
    return;
  for (int i = tid; i < kDM; i += blockDim.x) {
    s2[i] += sc * vr[i];
  }
  if (hc_attn_read != nullptr) {
    __syncthreads();
    __shared__ float hc_red[8];
    EngramHcReadOne(row_streams, hc_attn_read, attn_norm,
                    EngramHcRow(xa, hc_xa_f16 != 0, r, hc_ldo), hc_rms_eps,
                    hc_red, hc_xa_f16 != 0);
    if (hc_moe_read != nullptr) {
      EngramHcReadOne(row_streams, hc_moe_read, pre_exp_norm,
                      xs + static_cast<std::size_t>(r) * hc_ldo, hc_rms_eps,
                      hc_red, /*f16=*/false);
    }
  }
}

}  // namespace

void EngramRmsNormBf16(hipStream_t stream, const float* e_fp32,
                       const float* norm_e, std::uint16_t* e_bf16, int rows,
                       float eps) {
  if (rows <= 0)
    return;
  EngramRmsNormBf16Kernel<<<rows, 256, 0, stream>>>(e_fp32, norm_e, e_bf16,
                                                    eps);
}

void EngramProjectBf16(hipStream_t stream, hipblasHandle_t blas,
                       const std::uint16_t* e_bf16, const std::uint16_t* w_bf16,
                       float* out_f32, int rows) {
  if (rows <= 0)
    return;
  if (rows <= 8 || blas == nullptr) {
    const dim3 grid((kDM + 3) / 4, rows);
    EngramGemvBf16Kernel<<<grid, 128, 0, stream>>>(e_bf16, w_bf16, out_f32);
    return;
  }
  // Row-major out[rows, kDM] = e_bf16[rows, kDE] * w_bf16[kDM, kDE]^T
  // In column-major: out^T[kDM, rows] = w_bf16^T[kDM, kDE] * e_bf16[kDE, rows]
  const float alpha = 1.0f;
  const float beta = 0.0f;
  const hipblasStatus_t stream_st = hipblasSetStream(blas, stream);
  if (stream_st != HIPBLAS_STATUS_SUCCESS) {
    throw std::runtime_error("nemochonk engram: hipblasSetStream failed: " +
                             std::to_string(static_cast<int>(stream_st)));
  }
  const hipblasStatus_t st = hipblasGemmEx(
      blas, HIPBLAS_OP_T, HIPBLAS_OP_N, kDM, rows, kDE, &alpha, w_bf16,
      HIP_R_16BF, kDE, e_bf16, HIP_R_16BF, kDE, &beta, out_f32, HIP_R_32F, kDM,
      HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT);
  if (st != HIPBLAS_STATUS_SUCCESS) {
    throw std::runtime_error("nemochonk engram: hipblasGemmEx failed: " +
                             std::to_string(static_cast<int>(st)));
  }
}

void EngramGateInjectS2(hipStream_t stream, float* streams, const float* k_f32,
                        const float* v_f32, const float* valid,
                        const float* norm_h, const float* norm_k, float eps,
                        float gate_bias, float tau, float gamma, float alpha,
                        int rows, unsigned int* active_count_dev,
                        const HcReadRefresh* refresh) {
  if (rows <= 0 || alpha == 0.0f)
    return;
  const bool has_refresh =
      refresh != nullptr && refresh->hc_attn_read != nullptr;
  EngramGateInjectS2Kernel<<<rows, 256, 0, stream>>>(
      streams, k_f32, v_f32, valid, norm_h, norm_k, eps, gate_bias, tau, gamma,
      alpha, active_count_dev, has_refresh ? refresh->hc_attn_read : nullptr,
      has_refresh ? refresh->attn_norm : nullptr,
      has_refresh ? refresh->xa : nullptr,
      has_refresh ? refresh->hc_moe_read : nullptr,
      has_refresh ? refresh->pre_exp_norm : nullptr,
      has_refresh ? refresh->xs : nullptr,
      has_refresh ? refresh->rms_eps : 1e-5f, has_refresh ? refresh->ldo : kDM,
      (has_refresh && refresh->xa_f16) ? 1 : 0);
}

}  // namespace gufo::models::nemochonk::hipk
