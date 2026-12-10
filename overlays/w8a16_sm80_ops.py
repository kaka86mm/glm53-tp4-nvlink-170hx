# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SM80 zero-repack INT8 dense decode & unified prefill/decode weight engine.

Uses the exact same row-major ``[N, K] int8`` weight + ``[N] fp32`` per-channel
scale shared 1:1 with prefill CUTLASS W8A8 (``b_col = w_i8.t()``), eliminating
duplicate BF16/INT8 copies (~3.5 GiB/GPU reclaimed into GPU Resident KV) while
accelerating every decode batch regime on CMP 170HX / GA100 (sm_80):

- ``M == 1``: ``w8a16_gemv_kernel`` (true W8A16, 0 activation quant, 512B-burst
  vectorized loads, intra-CTA KW reduction, 0 spill, 1.52-1.98x vs BF16).
- ``2 <= M <= 16``: ``w8a16_mma_kw_kernel`` (true W8A16, 0 activation quant,
  zero barriers in K-loop via L1-cached ``ldg_ca_u4`` X loads + 2-stage register
  prefetch on W + K-permuted ``mma.m16n8k16.f32.bf16``, 0 spill, ~1.52-1.55x at
  M=2..8 and ~1.29x at M=16, up to 2.03x / 1665 GB/s on ``lm_head``).
- ``17 <= M <= 256``: ``fast_row_quant_s8`` (~3 us) + ``w8a8_mma_kw_kernel``
  (for narrow-K ``kda_o_proj`` at M <= 32) or ``cutlass_scaled_mm`` (CUDA-graph
  safe via persistent per-lane workspaces, 0 regression at C=8/C=16/C=32).
- ``M > 256`` (prefill): ``ops.scaled_int8_quant`` + ``ops.cutlass_scaled_mm``.

Non-reclaimed narrow shapes (e.g. ``shared_experts.gate_up_proj`` N=1024) keep
their BF16 weight so they take true W8A16 at M <= 12 and fall back cleanly to
BF16 at M >= 16..256 (0 regression at C=8/C=16/C=32).
"""

from __future__ import annotations

import fcntl
import hashlib
import importlib.util
import os
from pathlib import Path
from typing import Any

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

_CUDA_SRC = r"""
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

namespace {

__device__ __forceinline__ void unpack_s8x4_to_f32x4(
    uint32_t r, float &f0, float &f1, float &f2, float &f3
) {
    uint32_t u = r ^ 0x80808080u;
    f0 = __uint_as_float(__byte_perm(u, 0x4B000000u, 0x7650)) - 8388736.0f;
    f1 = __uint_as_float(__byte_perm(u, 0x4B000000u, 0x7651)) - 8388736.0f;
    f2 = __uint_as_float(__byte_perm(u, 0x4B000000u, 0x7652)) - 8388736.0f;
    f3 = __uint_as_float(__byte_perm(u, 0x4B000000u, 0x7653)) - 8388736.0f;
}

__device__ __forceinline__ void unpack_s8x4_to_bf16x2(
    uint32_t r, uint32_t &lo, uint32_t &hi
) {
    float f0, f1, f2, f3;
    unpack_s8x4_to_f32x4(r, f0, f1, f2, f3);
    asm volatile("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(lo) : "f"(f0), "f"(f1));
    asm volatile("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(hi) : "f"(f2), "f"(f3));
}

__device__ __forceinline__ void unpack_bf16x2_to_f32x2(
    uint32_t b, float &f0, float &f1
) {
    f0 = __uint_as_float((b & 0xFFFFu) << 16);
    f1 = __uint_as_float(b & 0xFFFF0000u);
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float &d0, float &d1, float &d2, float &d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

__device__ __forceinline__ void mma_m16n8k32_s8(
    int &d0, int &d1, int &d2, int &d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

__device__ __forceinline__ uint4 ldg_cs_u4(const void* ptr) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint4 ldg_ca_u4(const void* ptr) {
    uint4 v;
    asm volatile("ld.global.ca.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint2 ldg_ca_u2(const void* ptr) {
    uint2 v;
    asm volatile("ld.global.ca.v2.u32 {%0, %1}, [%2];"
                 : "=r"(v.x), "=r"(v.y)
                 : "l"(ptr));
    return v;
}

// =========================================================================
// 1. TRUE W8A16 LOW-REG 512B-BURST GEMV (M = 1..2)
// =========================================================================
template <int M_FIX, int RN, int NW_N, int KW>
__global__ void __launch_bounds__(NW_N * KW * 32)
w8a16_gemv_kernel(
    const __nv_bfloat16* __restrict__ X,
    const int8_t* __restrict__ W,
    const float* __restrict__ S,
    __nv_bfloat16* __restrict__ Y,
    int M, int N, int K
) {
    if (blockIdx.x * NW_N * RN >= N) return;
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int wn      = warp_id / KW;
    const int wk      = warp_id % KW;
    const int n0      = (blockIdx.x * NW_N + wn) * RN;

    float acc[RN][M_FIX];
    #pragma unroll
    for (int r = 0; r < RN; ++r)
        #pragma unroll
        for (int m = 0; m < M_FIX; ++m)
            acc[r][m] = 0.0f;

    const int k_chunks = K >> 9; // K / 512
    const int8_t* w_base = W + (size_t)n0 * K + lane * 16;

    if (n0 < N) {
        for (int it = wk; it < k_chunks; it += KW) {
            const int k_off = it * 512 + lane * 16;
            uint4 wv[RN];
            #pragma unroll
            for (int r = 0; r < RN; ++r) {
                wv[r] = (n0 + r < N)
                    ? ldg_cs_u4(w_base + (size_t)r * K + (size_t)it * 512)
                    : make_uint4(0, 0, 0, 0);
            }
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                float wf[RN][4];
                #pragma unroll
                for (int r = 0; r < RN; ++r) {
                    uint32_t wu = (g == 0) ? wv[r].x
                                : (g == 1) ? wv[r].y
                                : (g == 2) ? wv[r].z : wv[r].w;
                    unpack_s8x4_to_f32x4(wu, wf[r][0], wf[r][1], wf[r][2], wf[r][3]);
                }
                #pragma unroll
                for (int m = 0; m < M_FIX; ++m) {
                    if (m < M) {
                        const uint2 xv = ldg_ca_u2(X + (size_t)m * K + k_off + g * 4);
                        float x0, x1, x2, x3;
                        unpack_bf16x2_to_f32x2(xv.x, x0, x1);
                        unpack_bf16x2_to_f32x2(xv.y, x2, x3);
                        #pragma unroll
                        for (int r = 0; r < RN; ++r) {
                            acc[r][m] = fmaf(wf[r][0], x0, acc[r][m]);
                            acc[r][m] = fmaf(wf[r][1], x1, acc[r][m]);
                            acc[r][m] = fmaf(wf[r][2], x2, acc[r][m]);
                            acc[r][m] = fmaf(wf[r][3], x3, acc[r][m]);
                        }
                    }
                }
            }
        }
        #pragma unroll
        for (int r = 0; r < RN; ++r) {
            #pragma unroll
            for (int m = 0; m < M_FIX; ++m) {
                float v = acc[r][m];
                v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
                v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
                v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
                v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
                v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
                acc[r][m] = v;
            }
        }
    }

    if constexpr (KW == 1) {
        if (lane == 0 && n0 < N) {
            #pragma unroll
            for (int r = 0; r < RN; ++r) {
                if (n0 + r >= N) continue;
                const float sc = S[n0 + r];
                #pragma unroll
                for (int m = 0; m < M_FIX; ++m) {
                    if (m < M) {
                        Y[(size_t)m * N + (n0 + r)] = __float2bfloat16(acc[r][m] * sc);
                    }
                }
            }
        }
    } else {
        __shared__ float smem_red[NW_N][KW][RN][M_FIX];
        if (lane == 0) {
            #pragma unroll
            for (int r = 0; r < RN; ++r)
                #pragma unroll
                for (int m = 0; m < M_FIX; ++m)
                    smem_red[wn][wk][r][m] = acc[r][m];
        }
        __syncthreads();
        if (wk == 0 && lane == 0 && n0 < N) {
            #pragma unroll
            for (int r = 0; r < RN; ++r) {
                if (n0 + r >= N) continue;
                const float sc = S[n0 + r];
                #pragma unroll
                for (int m = 0; m < M_FIX; ++m) {
                    if (m < M) {
                        float tot = 0.0f;
                        #pragma unroll
                        for (int k = 0; k < KW; ++k) tot += smem_red[wn][k][r][m];
                        Y[(size_t)m * N + (n0 + r)] = __float2bfloat16(tot * sc);
                    }
                }
            }
        }
    }
}

// =========================================================================
// 2. TRUE W8A16 ZERO-BARRIER KW-SPLIT MMA (M = 1..16)
// =========================================================================
template <int MT, int NW_N, int KW, int SPLIT_K>
__global__ void __launch_bounds__(NW_N * KW * 32)
w8a16_mma_kw_kernel(
    const __nv_bfloat16* __restrict__ X,
    const int8_t* __restrict__ W,
    const float* __restrict__ S,
    __nv_bfloat16* __restrict__ Y,
    float* __restrict__ P,
    int* __restrict__ LOCK,
    int M, int N, int K
) {
    constexpr int BM = MT * 8;
    constexpr int BN = NW_N * 16;
    constexpr int K_STEP = KW * 64;

    const int tid_blk = threadIdx.x;
    const int warp_id = tid_blk >> 5;
    const int lane    = tid_blk & 31;
    const int group   = lane >> 2;
    const int tid4    = lane & 3;
    const int wn      = warp_id / KW;
    const int wk      = warp_id % KW;

    const int bid_n = blockIdx.x;
    const int bid_k = blockIdx.y;
    const int bid_m = blockIdx.z;

    const int m_base = bid_m * BM;
    if (bid_n * BN >= N) return;
    const int n_base = bid_n * BN + wn * 16;

    const int total_k_iters = K / K_STEP;
    const int iters_per_sk = (total_k_iters + SPLIT_K - 1) / SPLIT_K;
    const int iter_start = bid_k * iters_per_sk;
    const int iter_end = min(total_k_iters, iter_start + iters_per_sk);

    float acc[MT][4];
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt)
        acc[mt][0] = acc[mt][1] = acc[mt][2] = acc[mt][3] = 0.0f;

    const int n_lo = n_base + group;
    const int n_hi = n_lo + 8;
    const int8_t* w_ptr_lo = W + (size_t)n_lo * K + wk * 64 + tid4 * 16;
    const int8_t* w_ptr_hi = W + (size_t)n_hi * K + wk * 64 + tid4 * 16;
    const int x_col_base = wk * 64 + tid4 * 16;

    if (iter_start < iter_end && n_base < N) {
        int k0 = iter_start * K_STEP;
        uint4 w_lo = ldg_cs_u4(w_ptr_lo + (size_t)k0);
        uint4 w_hi = ldg_cs_u4(w_ptr_hi + (size_t)k0);

        uint4 x_lo[MT], x_hi[MT];
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            int mg = m_base + mt * 8 + group;
            if (mg < M) {
                x_lo[mt] = ldg_ca_u4(X + (size_t)mg * K + k0 + x_col_base);
                x_hi[mt] = ldg_ca_u4(X + (size_t)mg * K + k0 + x_col_base + 8);
            } else {
                x_lo[mt] = make_uint4(0, 0, 0, 0);
                x_hi[mt] = make_uint4(0, 0, 0, 0);
            }
        }

        for (int it = iter_start; it < iter_end; ++it) {
            uint4 w_lo_n, w_hi_n;
            uint4 x_lo_n[MT], x_hi_n[MT];
            if (it + 1 < iter_end) {
                int kn = (it + 1) * K_STEP;
                w_lo_n = ldg_cs_u4(w_ptr_lo + (size_t)kn);
                w_hi_n = ldg_cs_u4(w_ptr_hi + (size_t)kn);
                #pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    int mg = m_base + mt * 8 + group;
                    if (mg < M) {
                        x_lo_n[mt] = ldg_ca_u4(X + (size_t)mg * K + kn + x_col_base);
                        x_hi_n[mt] = ldg_ca_u4(X + (size_t)mg * K + kn + x_col_base + 8);
                    } else {
                        x_lo_n[mt] = make_uint4(0, 0, 0, 0);
                        x_hi_n[mt] = make_uint4(0, 0, 0, 0);
                    }
                }
            }

            const uint32_t wlo_u[4] = {w_lo.x, w_lo.y, w_lo.z, w_lo.w};
            const uint32_t whi_u[4] = {w_hi.x, w_hi.y, w_hi.z, w_hi.w};
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                uint32_t a0, a2, a1, a3;
                unpack_s8x4_to_bf16x2(wlo_u[s], a0, a2);
                unpack_s8x4_to_bf16x2(whi_u[s], a1, a3);
                #pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    uint32_t b0, b1;
                    if (s == 0)      { b0 = x_lo[mt].x; b1 = x_lo[mt].y; }
                    else if (s == 1) { b0 = x_lo[mt].z; b1 = x_lo[mt].w; }
                    else if (s == 2) { b0 = x_hi[mt].x; b1 = x_hi[mt].y; }
                    else             { b0 = x_hi[mt].z; b1 = x_hi[mt].w; }
                    mma_m16n8k16_bf16(acc[mt][0], acc[mt][1], acc[mt][2], acc[mt][3],
                                      a0, a1, a2, a3, b0, b1);
                }
            }

            if (it + 1 < iter_end) {
                w_lo = w_lo_n; w_hi = w_hi_n;
                #pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    x_lo[mt] = x_lo_n[mt];
                    x_hi[mt] = x_hi_n[mt];
                }
            }
        }
    }

    if constexpr (KW > 1) {
        __shared__ float red[NW_N][KW][16][BM];
        if (n_base < N) {
            #pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                int m0 = mt * 8 + tid4 * 2;
                red[wn][wk][group    ][m0    ] = acc[mt][0];
                red[wn][wk][group    ][m0 + 1] = acc[mt][1];
                red[wn][wk][group + 8][m0    ] = acc[mt][2];
                red[wn][wk][group + 8][m0 + 1] = acc[mt][3];
            }
        }
        __syncthreads();
        if (wk != 0 || n_base >= N) return;
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            int m0 = mt * 8 + tid4 * 2;
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            #pragma unroll
            for (int k = 0; k < KW; ++k) {
                s0 += red[wn][k][group    ][m0    ];
                s1 += red[wn][k][group    ][m0 + 1];
                s2 += red[wn][k][group + 8][m0    ];
                s3 += red[wn][k][group + 8][m0 + 1];
            }
            acc[mt][0] = s0; acc[mt][1] = s1; acc[mt][2] = s2; acc[mt][3] = s3;
        }
    } else if (n_base >= N) return;

    if constexpr (SPLIT_K == 1) {
        const float sc_lo = S[n_lo], sc_hi = S[n_hi];
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            int m0 = m_base + mt * 8 + tid4 * 2, m1 = m0 + 1;
            if (m0 < M) {
                Y[(size_t)m0 * N + n_lo] = __float2bfloat16(acc[mt][0] * sc_lo);
                Y[(size_t)m0 * N + n_hi] = __float2bfloat16(acc[mt][2] * sc_hi);
            }
            if (m1 < M) {
                Y[(size_t)m1 * N + n_lo] = __float2bfloat16(acc[mt][1] * sc_lo);
                Y[(size_t)m1 * N + n_hi] = __float2bfloat16(acc[mt][3] * sc_hi);
            }
        }
    } else {
        float* p_slice = P + (size_t)bid_k * M * N;
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            int m0 = m_base + mt * 8 + tid4 * 2, m1 = m0 + 1;
            if (m0 < M) {
                asm volatile("st.global.cg.f32 [%0], %1;" :: "l"(p_slice + (size_t)m0 * N + n_lo), "f"(acc[mt][0]));
                asm volatile("st.global.cg.f32 [%0], %1;" :: "l"(p_slice + (size_t)m0 * N + n_hi), "f"(acc[mt][2]));
            }
            if (m1 < M) {
                asm volatile("st.global.cg.f32 [%0], %1;" :: "l"(p_slice + (size_t)m1 * N + n_lo), "f"(acc[mt][1]));
                asm volatile("st.global.cg.f32 [%0], %1;" :: "l"(p_slice + (size_t)m1 * N + n_hi), "f"(acc[mt][3]));
            }
        }
        // GPU-scope fence on ALL 32 lanes before lane 0 signals arrival so
        // lanes 1..31 st.global.cg writes are ordered before atom.release.gpu.
        __threadfence();
        __syncwarp();
        int arrived = 0, lock_idx = (bid_m * gridDim.x + bid_n) * NW_N + wn;
        if (lane == 0) {
            asm volatile("atom.global.release.gpu.add.s32 %0, [%1], 1;"
                         : "=r"(arrived) : "l"(LOCK + lock_idx));
        }
        arrived = __shfl_sync(0xFFFFFFFFu, arrived, 0);
        if (arrived == SPLIT_K - 1) {
            if (lane == 0) {
                int old;
                asm volatile("atom.global.acquire.gpu.exch.b32 %0, [%1], 0;"
                             : "=r"(old) : "l"(LOCK + lock_idx));
            }
            __syncwarp();
            __threadfence();
            const float sc_lo = S[n_lo], sc_hi = S[n_hi];
            #pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                int m0 = m_base + mt * 8 + tid4 * 2, m1 = m0 + 1;
                float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
                #pragma unroll
                for (int sk = 0; sk < SPLIT_K; ++sk) {
                    const float* ps = P + (size_t)sk * M * N;
                    if (m0 < M) {
                        float v0, v2;
                        asm volatile("ld.global.cv.f32 %0, [%1];" : "=f"(v0) : "l"(ps + (size_t)m0 * N + n_lo));
                        asm volatile("ld.global.cv.f32 %0, [%1];" : "=f"(v2) : "l"(ps + (size_t)m0 * N + n_hi));
                        t0 += v0; t2 += v2;
                    }
                    if (m1 < M) {
                        float v1, v3;
                        asm volatile("ld.global.cv.f32 %0, [%1];" : "=f"(v1) : "l"(ps + (size_t)m1 * N + n_lo));
                        asm volatile("ld.global.cv.f32 %0, [%1];" : "=f"(v3) : "l"(ps + (size_t)m1 * N + n_hi));
                        t1 += v1; t3 += v3;
                    }
                }
                if (m0 < M) {
                    Y[(size_t)m0 * N + n_lo] = __float2bfloat16(t0 * sc_lo);
                    Y[(size_t)m0 * N + n_hi] = __float2bfloat16(t2 * sc_hi);
                }
                if (m1 < M) {
                    Y[(size_t)m1 * N + n_lo] = __float2bfloat16(t1 * sc_lo);
                    Y[(size_t)m1 * N + n_hi] = __float2bfloat16(t3 * sc_hi);
                }
            }
        }
    }
}

// =========================================================================
// 3. ZERO-UNPACK S8 ZERO-BARRIER KW-SPLIT MMA (M = 17..32 on medium shapes)
// =========================================================================
template <int MT, int NW_N, int KW>
__global__ void __launch_bounds__(NW_N * KW * 32)
w8a8_mma_kw_kernel(
    const int8_t* __restrict__ XQ,
    const float* __restrict__ XS,
    const int8_t* __restrict__ W,
    const float* __restrict__ WS,
    __nv_bfloat16* __restrict__ Y,
    int M, int N, int K
) {
    constexpr int BM = MT * 8;
    constexpr int BN = NW_N * 16;
    constexpr int K_STEP = KW * 64;

    const int tid_blk = threadIdx.x;
    const int warp_id = tid_blk >> 5;
    const int lane    = tid_blk & 31;
    const int group   = lane >> 2;
    const int tid4    = lane & 3;
    const int wn      = warp_id / KW;
    const int wk      = warp_id % KW;

    const int bid_n = blockIdx.x;
    const int bid_m = blockIdx.z;

    const int m_base = bid_m * BM;
    if (bid_n * BN >= N) return;
    const int n_base = bid_n * BN + wn * 16;

    const int total_k_iters = K / K_STEP;

    int acc[MT][4];
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt)
        acc[mt][0] = acc[mt][1] = acc[mt][2] = acc[mt][3] = 0;

    const int n_lo = n_base + group;
    const int n_hi = n_lo + 8;
    const int8_t* w_ptr_lo = W + (size_t)n_lo * K + wk * 64 + tid4 * 16;
    const int8_t* w_ptr_hi = W + (size_t)n_hi * K + wk * 64 + tid4 * 16;
    const int x_col_base = wk * 64 + tid4 * 16;

    if (total_k_iters > 0 && n_base < N) {
        uint4 w_lo = ldg_cs_u4(w_ptr_lo);
        uint4 w_hi = ldg_cs_u4(w_ptr_hi);
        uint4 xv[MT];
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            int mg = m_base + mt * 8 + group;
            xv[mt] = (mg < M) ? ldg_ca_u4(XQ + (size_t)mg * K + x_col_base)
                              : make_uint4(0, 0, 0, 0);
        }

        for (int it = 0; it < total_k_iters; ++it) {
            uint4 w_lo_n, w_hi_n, xv_n[MT];
            if (it + 1 < total_k_iters) {
                int kn = (it + 1) * K_STEP;
                w_lo_n = ldg_cs_u4(w_ptr_lo + (size_t)kn);
                w_hi_n = ldg_cs_u4(w_ptr_hi + (size_t)kn);
                #pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    int mg = m_base + mt * 8 + group;
                    xv_n[mt] = (mg < M) ? ldg_ca_u4(XQ + (size_t)mg * K + kn + x_col_base)
                                        : make_uint4(0, 0, 0, 0);
                }
            }
            #pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                mma_m16n8k32_s8(acc[mt][0], acc[mt][1], acc[mt][2], acc[mt][3],
                                w_lo.x, w_hi.x, w_lo.y, w_hi.y, xv[mt].x, xv[mt].y);
                mma_m16n8k32_s8(acc[mt][0], acc[mt][1], acc[mt][2], acc[mt][3],
                                w_lo.z, w_hi.z, w_lo.w, w_hi.w, xv[mt].z, xv[mt].w);
            }
            if (it + 1 < total_k_iters) {
                w_lo = w_lo_n; w_hi = w_hi_n;
                #pragma unroll
                for (int mt = 0; mt < MT; ++mt) xv[mt] = xv_n[mt];
            }
        }
    }

    if constexpr (KW > 1) {
        __shared__ int red[NW_N][KW][16][BM];
        if (n_base < N) {
            #pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                int m0 = mt * 8 + tid4 * 2;
                red[wn][wk][group    ][m0    ] = acc[mt][0];
                red[wn][wk][group    ][m0 + 1] = acc[mt][1];
                red[wn][wk][group + 8][m0    ] = acc[mt][2];
                red[wn][wk][group + 8][m0 + 1] = acc[mt][3];
            }
        }
        __syncthreads();
        if (wk != 0 || n_base >= N) return;
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            int m0 = mt * 8 + tid4 * 2;
            int s0 = 0, s1 = 0, s2 = 0, s3 = 0;
            #pragma unroll
            for (int k = 0; k < KW; ++k) {
                s0 += red[wn][k][group    ][m0    ];
                s1 += red[wn][k][group    ][m0 + 1];
                s2 += red[wn][k][group + 8][m0    ];
                s3 += red[wn][k][group + 8][m0 + 1];
            }
            acc[mt][0] = s0; acc[mt][1] = s1; acc[mt][2] = s2; acc[mt][3] = s3;
        }
    } else if (n_base >= N) return;

    const float sc_lo = WS[n_lo], sc_hi = WS[n_hi];
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        int m0 = m_base + mt * 8 + tid4 * 2, m1 = m0 + 1;
        if (m0 < M) {
            float xs0 = XS[m0];
            Y[(size_t)m0 * N + n_lo] = __float2bfloat16((float)acc[mt][0] * xs0 * sc_lo);
            Y[(size_t)m0 * N + n_hi] = __float2bfloat16((float)acc[mt][2] * xs0 * sc_hi);
        }
        if (m1 < M) {
            float xs1 = XS[m1];
            Y[(size_t)m1 * N + n_lo] = __float2bfloat16((float)acc[mt][1] * xs1 * sc_lo);
            Y[(size_t)m1 * N + n_hi] = __float2bfloat16((float)acc[mt][3] * xs1 * sc_hi);
        }
    }
}

// =========================================================================
// 4. FAST LOW-LATENCY PER-ROW SYMMETRIC INT8 QUANT (1 CTA/row, 256 thr)
// =========================================================================
__global__ void __launch_bounds__(256)
fast_row_quant_s8_kernel(
    const __nv_bfloat16* __restrict__ X,
    int8_t* __restrict__ XQ,
    float* __restrict__ XS,
    int K
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const __nv_bfloat16* xr = X + (size_t)row * K;
    int8_t* xqr = XQ + (size_t)row * K;

    float amax = 0.0f;
    for (int k = tid * 8; k < K; k += 256 * 8) {
        uint4 v = *reinterpret_cast<const uint4*>(xr + k);
        uint32_t u[4] = {v.x, v.y, v.z, v.w};
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float f0 = fabsf(__uint_as_float((u[i] & 0xFFFFu) << 16));
            float f1 = fabsf(__uint_as_float(u[i] & 0xFFFF0000u));
            amax = fmaxf(amax, fmaxf(f0, f1));
        }
    }
    for (int off = 16; off > 0; off >>= 1)
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    __shared__ float sm[8];
    if ((tid & 31) == 0) sm[tid >> 5] = amax;
    __syncthreads();
    if (tid < 8) amax = sm[tid];
    else amax = 0.0f;
    if (tid < 32) {
        for (int off = 4; off > 0; off >>= 1)
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        if (tid == 0) sm[0] = fmaxf(amax, 1e-8f) / 127.0f;
    }
    __syncthreads();
    const float sc = sm[0];
    const float inv_sc = 1.0f / sc;
    if (tid == 0) XS[row] = sc;

    for (int k = tid * 8; k < K; k += 256 * 8) {
        uint4 v = *reinterpret_cast<const uint4*>(xr + k);
        uint32_t u[4] = {v.x, v.y, v.z, v.w};
        int8_t q[8];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float f0 = __uint_as_float((u[i] & 0xFFFFu) << 16) * inv_sc;
            float f1 = __uint_as_float(u[i] & 0xFFFF0000u) * inv_sc;
            int q0 = __float2int_rn(fminf(fmaxf(f0, -127.0f), 127.0f));
            int q1 = __float2int_rn(fminf(fmaxf(f1, -127.0f), 127.0f));
            q[i * 2 + 0] = (int8_t)q0;
            q[i * 2 + 1] = (int8_t)q1;
        }
        *reinterpret_cast<uint2*>(xqr + k) = *reinterpret_cast<const uint2*>(q);
    }
}

} // namespace

void run_w8a16_gemv(
    torch::Tensor X, torch::Tensor W, torch::Tensor S, torch::Tensor Y,
    int m_fix, int rn, int nw, int kw
) {
    c10::cuda::CUDAGuard guard(X.device());
    const int M = (int)X.size(0);
    const int K = (int)X.size(1);
    const int N = (int)W.size(0);
    TORCH_CHECK(X.is_contiguous() && W.is_contiguous() && S.is_contiguous() && Y.is_contiguous(),
                "w8a16_gemv requires contiguous tensors");
    TORCH_CHECK((K & 511) == 0, "w8a16_gemv requires K % 512 == 0");
    TORCH_CHECK((((uintptr_t)X.data_ptr() & 7) == 0) && (((uintptr_t)W.data_ptr() & 15) == 0),
                "w8a16_gemv alignment check failed");
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    #define DG(MF, RN, NW, KW) \
        if (m_fix == MF && rn == RN && nw == NW && kw == KW) { \
            const int grid = (N + NW * RN - 1) / (NW * RN); \
            w8a16_gemv_kernel<MF, RN, NW, KW><<<grid, NW * KW * 32, 0, stream>>>( \
                reinterpret_cast<const __nv_bfloat16*>(X.data_ptr()), \
                W.data_ptr<int8_t>(), S.data_ptr<float>(), \
                reinterpret_cast<__nv_bfloat16*>(Y.data_ptr()), M, N, K); \
            return; \
        }
    DG(1, 1, 1, 4) DG(1, 1, 2, 2) DG(1, 1, 4, 1)
    DG(1, 2, 2, 2) DG(1, 2, 4, 1)
    #undef DG
    TORCH_CHECK(false, "Unsupported w8a16_gemv config");
}

void run_w8a16_mma(
    torch::Tensor X, torch::Tensor W, torch::Tensor S, torch::Tensor Y,
    torch::Tensor P, torch::Tensor LOCK,
    int mt, int nw, int kw, int sk
) {
    c10::cuda::CUDAGuard guard(X.device());
    const int M = (int)X.size(0);
    const int K = (int)X.size(1);
    const int N = (int)W.size(0);
    TORCH_CHECK(X.is_contiguous() && W.is_contiguous() && S.is_contiguous() && Y.is_contiguous(),
                "w8a16_mma requires contiguous tensors");
    TORCH_CHECK((((uintptr_t)X.data_ptr() & 15) == 0) && (((uintptr_t)W.data_ptr() & 15) == 0),
                "w8a16_mma requires 16B-aligned X and W");
    TORCH_CHECK(K % (kw * 64) == 0, "w8a16_mma K alignment mismatch");
    TORCH_CHECK(sk == 1 || (size_t)sk * M * N <= (size_t)P.numel(),
                "w8a16_mma PBUF overflow");
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    #define DM(MT, NW, KW, SK) \
        if (mt == MT && nw == NW && kw == KW && sk == SK) { \
            dim3 g((N + NW * 16 - 1) / (NW * 16), SK, (M + MT * 8 - 1) / (MT * 8)); \
            TORCH_CHECK(SK == 1 || (size_t)g.z * g.x * NW <= (size_t)LOCK.numel(), \
                        "w8a16_mma LBUF overflow"); \
            w8a16_mma_kw_kernel<MT, NW, KW, SK><<<g, NW * KW * 32, 0, stream>>>( \
                reinterpret_cast<const __nv_bfloat16*>(X.data_ptr()), \
                W.data_ptr<int8_t>(), S.data_ptr<float>(), \
                reinterpret_cast<__nv_bfloat16*>(Y.data_ptr()), \
                P.data_ptr<float>(), LOCK.data_ptr<int>(), M, N, K); \
            return; \
        }
    DM(1, 1, 4, 1) DM(1, 1, 4, 2) DM(1, 1, 4, 4) DM(1, 1, 8, 1)
    DM(2, 1, 4, 1) DM(2, 1, 4, 4) DM(2, 1, 8, 1)
    #undef DM
    TORCH_CHECK(false, "Unsupported w8a16_mma config");
}

void run_w8a8_mma(
    torch::Tensor XQ, torch::Tensor XS, torch::Tensor W, torch::Tensor WS,
    torch::Tensor Y, int mt, int nw, int kw
) {
    c10::cuda::CUDAGuard guard(XQ.device());
    const int M = (int)XQ.size(0);
    const int K = (int)XQ.size(1);
    const int N = (int)W.size(0);
    TORCH_CHECK(XQ.is_contiguous() && XS.is_contiguous() && W.is_contiguous() &&
                WS.is_contiguous() && Y.is_contiguous(),
                "w8a8_mma requires contiguous tensors");
    TORCH_CHECK((((uintptr_t)XQ.data_ptr() & 15) == 0) && (((uintptr_t)W.data_ptr() & 15) == 0),
                "w8a8_mma requires 16B-aligned XQ and W");
    TORCH_CHECK(K % (kw * 64) == 0, "w8a8_mma K alignment mismatch");
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    #define D8(MT, NW, KW) \
        if (mt == MT && nw == NW && kw == KW) { \
            dim3 g((N + NW * 16 - 1) / (NW * 16), 1, (M + MT * 8 - 1) / (MT * 8)); \
            w8a8_mma_kw_kernel<MT, NW, KW><<<g, NW * KW * 32, 0, stream>>>( \
                XQ.data_ptr<int8_t>(), XS.data_ptr<float>(), \
                W.data_ptr<int8_t>(), WS.data_ptr<float>(), \
                reinterpret_cast<__nv_bfloat16*>(Y.data_ptr()), M, N, K); \
            return; \
        }
    D8(3, 2, 4) D8(4, 2, 4)
    #undef D8
    TORCH_CHECK(false, "Unsupported w8a8_mma config");
}

void run_fast_row_quant(
    torch::Tensor X, torch::Tensor XQ, torch::Tensor XS
) {
    c10::cuda::CUDAGuard guard(X.device());
    const int M = (int)X.size(0);
    const int K = (int)X.size(1);
    TORCH_CHECK(X.is_contiguous() && XQ.is_contiguous() && XS.is_contiguous(),
                "fast_row_quant requires contiguous tensors");
    TORCH_CHECK((K & 7) == 0, "fast_row_quant requires K % 8 == 0");
    TORCH_CHECK((((uintptr_t)X.data_ptr() & 15) == 0) && (((uintptr_t)XQ.data_ptr() & 7) == 0),
                "fast_row_quant alignment check failed");
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    fast_row_quant_s8_kernel<<<M, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(X.data_ptr()),
        XQ.data_ptr<int8_t>(), XS.data_ptr<float>(), K
    );
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("run_w8a16_gemv", &run_w8a16_gemv);
    m.def("run_w8a16_mma", &run_w8a16_mma);
    m.def("run_w8a8_mma", &run_w8a8_mma);
    m.def("run_fast_row_quant", &run_fast_row_quant);
}
"""

_EXT_MOD: Any = None
_WORKSPACES: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
_OPS_CACHE: tuple[Any, Any] | None = None

# Workspace dimensions (CUDA-graph persistent per (device, lane)):
#   PBUF: 4 * 16 * 8192 * 4B = 2.0 MiB  (SK <= 4, M <= 16, N <= 8192)
#   LBUF: 8192 * 4B = 32 KiB
#   XQBUF: 256 * 20480 * 1B = 5.0 MiB   (M <= 256, K <= 20480)
#   XSBUF: 256 * 4B = 1 KiB
_MAX_QUANT_M = 256
_MAX_QUANT_K = 20480
_PBUF_ELEMS = 4 * 16 * 8192
_LBUF_ELEMS = 8192

# Empirically measured best (RN, NW_N, KW) for M=1..2 on CMP 170HX (sm_80)
_GEMV_CFG: dict[tuple[int, int], tuple[int, int, int]] = {
    (6416, 4096):  (2, 4, 1),
    (4096, 2048):  (2, 2, 2),
    (4096, 4096):  (2, 2, 2),
    (1024, 4096):  (1, 1, 4),
    (4096, 512):   (2, 4, 1),
    (2048, 4096):  (1, 2, 2),
    (4096, 1536):  (2, 4, 1),
    (6144, 4096):  (1, 4, 1),
    (4096, 3072):  (2, 2, 2),
    (4096, 20480): (2, 2, 2),
    (1536, 4096):  (1, 1, 4),
    (2560, 4096):  (1, 2, 2),
    (4096, 1024):  (1, 4, 1),
    (38720, 4096): (2, 2, 2),
}

# Empirically measured best (NW_N, KW, SPLIT_K) for M=2..8 (MT=1) on sm_80
_MMA_MT1_CFG: dict[tuple[int, int], tuple[int, int, int]] = {
    (6416, 4096):  (1, 8, 1),
    (4096, 2048):  (1, 8, 1),
    (4096, 4096):  (1, 8, 1),
    (1024, 4096):  (1, 4, 4),
    (4096, 512):   (1, 8, 1),
    (2048, 4096):  (1, 4, 4),
    (4096, 1536):  (1, 8, 1),
    (6144, 4096):  (1, 8, 1),
    (4096, 3072):  (1, 8, 1),
    (4096, 20480): (1, 4, 2),
    (1536, 4096):  (1, 4, 4),
    (2560, 4096):  (1, 4, 4),
    (4096, 1024):  (1, 8, 1),
    (38720, 4096): (1, 8, 1),
}

# Empirically measured best (NW_N, KW, SPLIT_K) for M=9..16 (MT=2) on sm_80
_MMA_MT2_CFG: dict[tuple[int, int], tuple[int, int, int]] = {
    (6416, 4096):  (1, 4, 1),
    (4096, 2048):  (1, 8, 1),
    (4096, 4096):  (1, 8, 1),
    (1024, 4096):  (1, 4, 4),
    (4096, 512):   (1, 8, 1),
    (2048, 4096):  (1, 4, 4),
    (4096, 1536):  (1, 8, 1),
    (6144, 4096):  (1, 4, 1),
    (4096, 3072):  (1, 8, 1),
    (4096, 20480): (1, 4, 4),
    (1536, 4096):  (1, 4, 4),
    (2560, 4096):  (1, 4, 4),
    (4096, 1024):  (1, 8, 1),
    (38720, 4096): (1, 8, 1),
}

# Layer name substrings explicitly excluded from INT8 quantization:
#   - embed_tokens, kv_b_proj: non-linear / direct .weight indexing
#   - visual/vision: multimodal tower
#   - router/gate/tiny indexer projections (also filtered by N/K rules)
#   - Layer 44 final-layer outliers (>1.5% rel L2 error in all-45-layer scan)
_EXCLUDED_SUBSTRINGS = (
    "embed_tokens",
    "kv_b_proj",
    "visual",
    "vision",
    "f_b_proj",
    "g_b_proj",
    "wk_weights_proj",
    "index_kpool_compress_gate",
    "layers.44.self_attn.o_proj",
    "layers.44.mlp.shared_experts",
)


def is_decode_w8a16_enabled() -> bool:
    """True only when GLM5_DECODE_W8A16=1 AND the thin_gemm dispatch path is active.

    Prevents reclaiming BF16 weights when an operator disables VLLM_THIN_GEMM or
    enables VLLM_BATCH_INVARIANT (where dispatch_unquantized_gemm bypasses
    ampere_thin_gemm and calls F.linear directly on layer.weight).
    """
    if os.environ.get("GLM5_DECODE_W8A16", "0") != "1":
        return False
    try:
        from vllm import envs
        from vllm.platforms import current_platform

        if not envs.VLLM_THIN_GEMM or envs.VLLM_BATCH_INVARIANT:
            logger.warning_once(
                "[decode-w8a16] GLM5_DECODE_W8A16=1 ignored because "
                "VLLM_THIN_GEMM=%s, VLLM_BATCH_INVARIANT=%s",
                envs.VLLM_THIN_GEMM,
                envs.VLLM_BATCH_INVARIANT,
            )
            return False
        if not (
            current_platform.is_cuda()
            and current_platform.is_device_capability(80)
        ):
            return False
    except ImportError:
        if os.environ.get("VLLM_THIN_GEMM", "0") != "1":
            return False
        if os.environ.get("VLLM_BATCH_INVARIANT", "0") == "1":
            return False
    return True


def _get_cache_root(ext_name: str) -> Path:
    candidates = [
        os.environ.get("W8A16_SM80_CACHE_DIR"),
        os.path.join(os.environ.get("RECIPE_CACHE_ROOT", "/cache"), "w8a16_sm80_ops"),
        os.path.join(os.environ.get("HOME", "/cache"), ".cache", "w8a16_sm80_ops"),
    ]
    for c in candidates:
        if not c:
            continue
        p = Path(c)
        if (p / ext_name / f"{ext_name}.so").is_file():
            return p
    for c in candidates:
        if not c:
            continue
        p = Path(c)
        try:
            p.mkdir(parents=True, exist_ok=True)
            if os.access(p, os.W_OK):
                return p
        except OSError:
            continue
    raise RuntimeError("No writable cache directory for w8a16_sm80_ops.")


def _load_extension() -> Any:
    global _EXT_MOD
    if _EXT_MOD is not None:
        return _EXT_MOD

    src_hash = hashlib.sha256(_CUDA_SRC.encode("utf-8")).hexdigest()[:12]
    ext_name = f"w8a16_sm80_ext_{src_hash}"
    cache_root = _get_cache_root(ext_name)
    build_dir = cache_root / ext_name
    so_path = build_dir / f"{ext_name}.so"

    if so_path.is_file() and os.access(so_path, os.R_OK):
        spec = importlib.util.spec_from_file_location(ext_name, str(so_path))
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _EXT_MOD = mod
        return _EXT_MOD

    build_dir.mkdir(parents=True, exist_ok=True)
    lock_path = cache_root / f"{ext_name}.lock"

    with open(lock_path, "w") as lock_f:
        fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX)
        try:
            if so_path.is_file():
                spec = importlib.util.spec_from_file_location(ext_name, str(so_path))
                assert spec is not None and spec.loader is not None
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                _EXT_MOD = mod
                return _EXT_MOD

            from torch.utils.cpp_extension import load_inline

            logger.info("Compiling SM80 W8A16 dense kernel extension into %s ...", build_dir)
            mod = load_inline(
                name=ext_name,
                cpp_sources="",
                cuda_sources=_CUDA_SRC,
                extra_cuda_cflags=[
                    "-O3",
                    "-lineinfo",
                    "-gencode=arch=compute_80,code=sm_80",
                    "-Xptxas",
                    "-v",
                ],
                build_directory=str(build_dir),
                verbose=True,
                with_cuda=True,
            )
            _EXT_MOD = mod
            return _EXT_MOD
        finally:
            fcntl.flock(lock_f.fileno(), fcntl.LOCK_UN)


def ensure_compiled() -> Any:
    return _load_extension()


_TG74_LANE_BOX: list[int] | None = None
_TG74_LANE_INIT: bool = False


def _current_lane() -> int:
    global _TG74_LANE_BOX, _TG74_LANE_INIT
    if not _TG74_LANE_INIT:
        _TG74_LANE_INIT = True
        try:
            from vllm.sm80.kernels.thin_gemm import thin_gemm_v74 as _tg74

            box = getattr(_tg74, "_LANE", None)
            if isinstance(box, list) and box:
                _TG74_LANE_BOX = box
        except ImportError:
            _TG74_LANE_BOX = None
    if _TG74_LANE_BOX is not None:
        return int(_TG74_LANE_BOX[0])
    return 0


def _get_workspace(device: torch.device, lane: int | None = None):
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    lane_id = _current_lane() if lane is None else lane
    key = (dev_idx, lane_id)
    ws = _WORKSPACES.get(key)
    if ws is None:
        dev = torch.device("cuda", dev_idx)
        pbuf = torch.empty(_PBUF_ELEMS, dtype=torch.float32, device=dev)
        lbuf = torch.zeros(_LBUF_ELEMS, dtype=torch.int32, device=dev)
        xqbuf = torch.empty(_MAX_QUANT_M * _MAX_QUANT_K, dtype=torch.int8, device=dev)
        xsbuf = torch.empty(_MAX_QUANT_M, dtype=torch.float32, device=dev)
        ws = (pbuf, lbuf, xqbuf, xsbuf)
        _WORKSPACES[key] = ws
    return ws


def _get_vllm_w8a8_ops():
    global _OPS_CACHE
    if _OPS_CACHE is None:
        from vllm import _custom_ops as cops

        _OPS_CACHE = (cops.scaled_int8_quant, cops.cutlass_scaled_mm)
    return _OPS_CACHE


def warmup_w8a16_sm80(device: torch.device) -> None:
    """Compile extension & pre-allocate persistent workspaces for lanes 0 and 1
    BEFORE CUDA graph capture so no allocation ever lands in a graph pool."""
    if not is_decode_w8a16_enabled():
        return
    ext = _load_extension()
    for lane_id in (0, 1):
        _get_workspace(device, lane=lane_id)
    _get_vllm_w8a8_ops()
    # Run one tiny dummy launch per kernel family to prime CUDA module loading.
    pbuf, lbuf, xqbuf, xsbuf = _get_workspace(device, lane=0)
    x = torch.zeros((24, 512), dtype=torch.bfloat16, device=device)
    w = torch.zeros((32, 512), dtype=torch.int8, device=device)
    s = torch.ones((32,), dtype=torch.float32, device=device)
    y = torch.empty((24, 32), dtype=torch.bfloat16, device=device)
    xq = xqbuf[: 24 * 512].view(24, 512)
    xs = xsbuf[:24]
    ext.run_w8a16_gemv(x[:1], w, s, y[:1], 1, 1, 4, 1)
    ext.run_w8a16_mma(x[:4], w, s, y[:4], pbuf, lbuf, 1, 1, 8, 1)
    ext.run_fast_row_quant(x, xq, xs)
    ext.run_w8a8_mma(xq, xs, w, s, y, 3, 2, 4)


def _is_excluded_name(name: str) -> bool:
    for sub in _EXCLUDED_SUBSTRINGS:
        if sub in name:
            return True
    return False


def quantize_weight_per_channel_int8(
    w_bf16: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Symmetric per-channel INT8 quantization (chunked to avoid FP32 peaks)."""
    N, K = int(w_bf16.shape[0]), int(w_bf16.shape[1])
    w_data = w_bf16.data
    w_max = w_data.abs().amax(dim=1).float().clamp(min=1e-8)
    w_scale_1d = (w_max / 127.0).to(torch.float32).contiguous()
    w_i8 = torch.empty((N, K), dtype=torch.int8, device=w_data.device)
    for r0 in range(0, N, 1024):
        r1 = min(r0 + 1024, N)
        w_i8[r0:r1] = (
            (w_data[r0:r1].float() / w_scale_1d[r0:r1, None])
            .round_()
            .clamp_(-128, 127)
            .to(torch.int8)
        )
    b_col = w_i8.t()  # (K, N) column-major contiguous for cutlass_scaled_mm
    w_scale_2d = w_scale_1d.view(1, N).contiguous()
    return w_i8, b_col, w_scale_1d, w_scale_2d


def _find_embed_ptrs(models: list[torch.nn.Module]) -> set[int]:
    ptrs: set[int] = set()
    for m in models:
        if m is None:
            continue
        for name, mod in m.named_modules():
            if "embed_tokens" in name:
                w = getattr(mod, "weight", None)
                if isinstance(w, torch.Tensor) and w.numel() > 0:
                    ptrs.add(w.data_ptr())
    return ptrs


def quantize_and_reclaim_dense_weights(
    target_model: torch.nn.Module | None,
    draft_model: torch.nn.Module | None,
    device: torch.device,
) -> dict[str, Any]:
    """Quantize eligible BF16 dense projections to shared INT8 and reclaim
    duplicate BF16 weights before ``determine_available_memory()`` runs.

    Env flags:
      - ``GLM5_DECODE_W8A16=1`` (master switch)
      - ``GLM5_DECODE_W8A16_LM_HEAD=1`` (default 1)
      - ``GLM5_DECODE_W8A16_DFLASH=1`` (default 1)
      - ``GLM5_DECODE_W8A16_RECLAIM_BF16=1`` (default 1)
    """
    if not is_decode_w8a16_enabled():
        return {"enabled": False}

    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        UnquantizedEmbeddingMethod,
    )

    use_lm_head = os.environ.get("GLM5_DECODE_W8A16_LM_HEAD", "1") == "1"
    use_dflash = os.environ.get("GLM5_DECODE_W8A16_DFLASH", "1") == "1"
    reclaim_bf16 = os.environ.get("GLM5_DECODE_W8A16_RECLAIM_BF16", "1") == "1"

    models_all = [m for m in (target_model, draft_model) if m is not None]
    embed_ptrs = _find_embed_ptrs(models_all)

    seen_mods: set[int] = set()
    n_quant = 0
    n_reclaimed = 0
    int8_bytes = 0
    freed_bf16_bytes = 0

    def _process_model(model: torch.nn.Module | None, is_draft: bool) -> None:
        nonlocal n_quant, n_reclaimed, int8_bytes, freed_bf16_bytes
        if model is None:
            return
        for name, mod in model.named_modules():
            if id(mod) in seen_mods:
                continue
            if getattr(mod, "_w8a16_entry", None) is not None:
                seen_mods.add(id(mod))
                continue
            qmethod = getattr(mod, "quant_method", None)
            is_lin = isinstance(qmethod, UnquantizedLinearMethod)
            is_emb_head = isinstance(qmethod, UnquantizedEmbeddingMethod) and (
                "lm_head" in name
            )
            if not (is_lin or (is_emb_head and use_lm_head)):
                continue
            if "lm_head" in name and not use_lm_head:
                continue
            if _is_excluded_name(name):
                continue
            if getattr(mod, "bias", None) is not None:
                continue
            w = getattr(mod, "weight", None)
            if (
                not isinstance(w, torch.Tensor)
                or w.ndim != 2
                or w.dtype is not torch.bfloat16
                or not w.is_cuda
                or w.stride(1) != 1
            ):
                continue
            if w.data_ptr() in embed_ptrs:
                continue  # Never quantize/reclaim tied embed_tokens!

            N, K = int(w.shape[0]), int(w.shape[1])
            if (N & 15) != 0 or (K & 511) != 0:
                continue

            # Eligibility & reclamation policy:
            #   - Big/medium dense layers (N >= 2048 and K >= 1536):
            #     quantize AND reclaim BF16 (wins across M=1..9223, frees ~3.5 GiB).
            #   - Narrow target shared_experts.gate_up_proj (N=1024, K=4096):
            #     quantize WITHOUT reclaiming BF16 (already needed for prefill W8A8,
            #     gives free win at M<=12, falls back to BF16 at M>=16..256).
            #   - Skip tiny shapes (router N=288, shared_down K=512, dflash_qkv N=1536,
            #     dflash_o K=1024) to avoid extra VRAM and keep M>=32 fast in BF16.
            is_big = N >= 2048 and K >= 1536
            is_shared_gu = (not is_draft) and (N == 1024) and (K == 4096) and (
                "shared_experts.gate_up_proj" in name
            )
            if not (is_big or is_shared_gu):
                continue

            seen_mods.add(id(mod))
            w_i8, b_col, w_scale_1d, w_scale_2d = quantize_weight_per_channel_int8(w)
            do_reclaim = bool(reclaim_bf16 and is_big)

            # Register as non-persistent buffers so memory inventory accounts for INT8.
            mod.register_buffer("_w8a16_w", w_i8, persistent=False)
            mod.register_buffer("_w8a16_s", w_scale_1d, persistent=False)
            mod._w8a16_entry = (
                w_i8,
                b_col,
                w_scale_1d,
                w_scale_2d,
                N,
                K,
                do_reclaim,
            )

            n_quant += 1
            int8_bytes += w_i8.numel() + w_scale_1d.numel() * 4

            if do_reclaim:
                bf16_b = w.numel() * 2
                # Keep dtype=torch.bfloat16 (e.g. qwen3_dflash.py:940 checks .dtype)
                # while setting 1-D empty storage so BF16 thin_gemm/concat auto-skip it.
                w.data = torch.empty((0,), dtype=torch.bfloat16, device=w_i8.device)
                n_reclaimed += 1
                freed_bf16_bytes += bf16_b

    _process_model(target_model, is_draft=False)
    if use_dflash:
        _process_model(draft_model, is_draft=True)

    # Pre-compile extension and allocate persistent workspaces before KV sizing
    warmup_w8a16_sm80(device)
    torch.cuda.empty_cache()

    net_saved_mib = (freed_bf16_bytes - int8_bytes) / (1024 * 1024)
    if device.index in (None, 0):
        logger.info(
            "[decode-w8a16] quantized %d dense weights (%.1f MiB INT8), "
            "reclaimed %d BF16 weights (%.1f MiB freed, net %.1f MiB vs BF16-only; "
            "lm_head=%d, dflash=%d, reclaim=%d)",
            n_quant,
            int8_bytes / (1024 * 1024),
            n_reclaimed,
            freed_bf16_bytes / (1024 * 1024),
            net_saved_mib,
            int(use_lm_head),
            int(use_dflash),
            int(reclaim_bf16),
        )
    return {
        "enabled": True,
        "n_quant": n_quant,
        "n_reclaimed": n_reclaimed,
        "int8_mib": int8_bytes / (1024 * 1024),
        "freed_bf16_mib": freed_bf16_bytes / (1024 * 1024),
    }


def w8a16_linear(
    x: torch.Tensor,
    entry: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int, int, bool],
) -> torch.Tensor | None:
    """Dispatch a quantized dense linear projection across all M regimes.

    Returns ``None`` ONLY when ``not reclaimed_bf16`` and BF16 is preferred
    (``M >= 13`` on narrow ``N=1024`` layers), allowing the caller to fall back
    to the intact BF16 weight cleanly. When ``reclaimed_bf16`` is True, ALWAYS
    returns a valid BF16 output tensor for every M >= 0.
    """
    w_i8, b_col, w_scale_1d, w_scale_2d, N, K, reclaimed_bf16 = entry

    orig_ndim = x.ndim
    orig_dtype = x.dtype
    if orig_ndim == 2:
        x2 = x
    else:
        orig_shape = x.shape
        x2 = x.reshape(-1, x.shape[-1])

    M = int(x2.shape[0])
    if M == 0:
        out_empty = torch.empty((0, N), dtype=orig_dtype, device=x.device)
        return out_empty if orig_ndim == 2 else out_empty.view(*orig_shape[:-1], N)

    # Non-reclaimed narrow layers (shared_experts.gate_up_proj N=1024):
    # W8A16 wins at M <= 12; BF16 wins at 13 <= M < 320.
    if (not reclaimed_bf16) and (13 <= M < 320):
        return None

    x_bf = x2 if (x2.dtype is torch.bfloat16 and x2.is_contiguous()) else (
        x2.to(torch.bfloat16).contiguous()
    )

    ext = _EXT_MOD if _EXT_MOD is not None else _load_extension()

    if M == 1:
        y = torch.empty((1, N), dtype=torch.bfloat16, device=x_bf.device)
        cfg = _GEMV_CFG.get((N, K))
        if cfg is None:
            cfg = (1, 2, 2) if K >= 1024 else (1, 4, 1)
        ext.run_w8a16_gemv(x_bf, w_i8, w_scale_1d, y, 1, cfg[0], cfg[1], cfg[2])
    elif M <= 16:
        y = torch.empty((M, N), dtype=torch.bfloat16, device=x_bf.device)
        pbuf, lbuf, _, _ = _get_workspace(x_bf.device)
        mt = 1 if M <= 8 else 2
        cfg = (_MMA_MT1_CFG if mt == 1 else _MMA_MT2_CFG).get((N, K))
        if cfg is None:
            cfg = (1, 8, 1) if (K % 512 == 0) else (1, 4, 1)
        # Guard PBUF capacity for any unexpected wide shape with SK > 1
        nw, kw, sk = cfg
        if sk > 1 and sk * M * N > _PBUF_ELEMS:
            sk = 1
        ext.run_w8a16_mma(x_bf, w_i8, w_scale_1d, y, pbuf, lbuf, mt, nw, kw, sk)
    elif M <= _MAX_QUANT_M and K <= _MAX_QUANT_K:
        _, _, xqbuf, xsbuf = _get_workspace(x_bf.device)
        xq = xqbuf[: M * K].view(M, K)
        xs_1d = xsbuf[:M]
        ext.run_fast_row_quant(x_bf, xq, xs_1d)
        if M <= 32 and N == 4096 and K == 2048:
            y = torch.empty((M, N), dtype=torch.bfloat16, device=x_bf.device)
            mt = 3 if M <= 24 else 4
            ext.run_w8a8_mma(xq, xs_1d, w_i8, w_scale_1d, y, mt, 2, 4)
        else:
            _, cutlass_scaled_mm = _get_vllm_w8a8_ops()
            y = cutlass_scaled_mm(xq, b_col, xs_1d.view(M, 1), w_scale_2d, torch.bfloat16)
    else:
        scaled_int8_quant, cutlass_scaled_mm = _get_vllm_w8a8_ops()
        xq, xs, _ = scaled_int8_quant(x_bf, symmetric=True)
        y = cutlass_scaled_mm(xq, b_col, xs, w_scale_2d, torch.bfloat16)

    if orig_dtype is not torch.bfloat16:
        y = y.to(orig_dtype)
    if orig_ndim != 2:
        y = y.view(*orig_shape[:-1], N)
    return y
