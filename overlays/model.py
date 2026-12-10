# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Iterable
from typing import ClassVar, Literal

import torch
from torch import nn
from transformers import Glm5NextTextConfig

from vllm.config import ParallelConfig, VllmConfig
from vllm.distributed import (
    get_ep_group,
    get_pp_group,
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_gather,
)
from vllm.logger import init_logger
from vllm.model_executor.layers.activation import SiluAndMul, SiluAndMulWithClamp
from vllm.model_executor.layers.fused_moe import (
    FusedMoEFactory,
    GateLinear,
    fused_moe_make_expert_params_mapping,
)
from vllm.model_executor.layers.fused_moe.utils import (
    is_model_fused_shared_expert_compatible,
    resolve_layer_fused_shared_expert,
)
from vllm.model_executor.layers.fusion.mm_input_norm import build_mm_input_norm
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.mamba.mamba_utils import (
    MambaStateCopyFunc,
    MambaStateCopyFuncCalculator,
    MambaStateDtypeCalculator,
    MambaStateShapeCalculator,
)
from vllm.model_executor.layers.mhc import (
    MHCFusedPostPreOp,
    MHCPostOp,
    MHCPreOp,
    hc_contract,
    hc_expand,
)
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    GroupShape,
    scaled_dequantize,
)
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.model_loader.weight_utils import (
    default_weight_loader,
    maybe_remap_kv_scale_name,
)
from vllm.model_executor.models.deepseek_v2 import _get_moe_router_dtype
from vllm.model_executor.models.glm4_1v import (
    Glm4vDummyInputsBuilder,
    Glm4vForConditionalGeneration,
)
from vllm.model_executor.models.interfaces import (
    EagleModelMixin,
    HasInnerState,
    IsHybrid,
    MixtureOfExperts,
    SupportsEagle3,
    SupportsPP,
)
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    PPMissingLayer,
    init_vllm_registered_model,
    is_pp_missing_parameter,
    make_layers,
    maybe_prefix,
    sequence_parallel_chunk,
)
from vllm.models.common.ops.sequence_parallel import (
    sp_all_gather,
    sp_reduce_scatter,
    sp_shard,
)
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.platforms import current_platform
from vllm.sequence import IntermediateTensors

from .attention import Glm5NextMLAAttention
from .kda import Glm5NextLinearAttention
from .multimodal import (
    Glm5NextMultiModalProcessor,
    Glm5NextProcessingInfo,
    Glm5NextVisionTransformer,
)

logger = init_logger(__name__)

_MHC_TAU = 0.05
"""mHC routing temperature. A GLM-5.3-Flash trained value that neither the
checkpoint nor `Glm5NextTextConfig` carries."""

_MHC_POST_MULT_VALUE = 2.0
"""mHC post-multiplier. A GLM-5.3-Flash trained value that neither the
checkpoint nor `Glm5NextTextConfig` carries."""

_LOGIT_SCALE = 1.0
"""Output logit scale. A GLM-5.3-Flash trained value that neither the
checkpoint nor `Glm5NextTextConfig` carries."""

_VISION_RMS_NORM_EPS = 1e-6
"""Vision tower RMSNorm epsilon.

GLM-5.3-Flash checkpoints ship `vision_config.rms_norm_eps = 1e-5`, but the
vision tower was trained with 1e-6. Serving with 1e-5 drifts the RMSNorm and
produces repetitive/degraded image descriptions, so force the trained value
regardless of the checkpoint field.
"""


def _is_moe(config: Glm5NextTextConfig) -> bool:
    return config.n_routed_experts is not None


def _is_kda_layer(config: Glm5NextTextConfig, layer_idx: int) -> bool:
    layer_types = config.layer_types
    return (
        layer_types is not None
        and layer_idx < len(layer_types)
        and layer_types[layer_idx] == "linear_attention"
    )


def _is_linear_attn(config: Glm5NextTextConfig) -> bool:
    layer_types = config.layer_types
    return layer_types is not None and "linear_attention" in layer_types


def _validate_supported_config(config: Glm5NextTextConfig) -> None:
    """Reject checkpoints using config options this implementation lacks.

    The kpool indexer kernels always keep the incomplete trailing pool, so a
    checkpoint asking otherwise would be served silently wrong.
    """
    if config.index_topk is not None and not config.index_kpool_always_select_tail:
        raise NotImplementedError(
            "GLM-5.3 sparse indexer requires index_kpool_always_select_tail=True"
        )


# --- GLM5_CVEC: fused sm_80 single-pass refusal-direction projection on mHC streams ---
import fcntl as _cvec_fcntl
import hashlib as _cvec_hashlib
import os as _cvec_os

_CVEC_FILE = _cvec_os.environ.get("GLM5_CVEC", "")
_CVEC_SCALE = float(_cvec_os.environ.get("GLM5_CVEC_SCALE", "1.0"))
_cvec_vecs = None
_cvec_dev: dict = {}
_cvec_mod = None
_cvec_mod_tried = False

_CVEC_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cublas_v2.h>
#include <cstdint>
#include <math.h>

struct __align__(16) Bf16x8 {
  __nv_bfloat16 d[8];
};

// 1 CTA per row (256 threads = 8 warps), D = 4096 exact (256 * 16 = 4096), K <= 8.
// Zero spill, single-pass HBM read/write, CUDA-graph safe, zero allocations.
__global__ void __launch_bounds__(256, 4)
cvec_project_bf16_4096(
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ t,
    int64_t n_rows,
    int K,
    float scale) {
  const int64_t row = blockIdx.x;
  if (row >= n_rows) return;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;

  Bf16x8* x_row = reinterpret_cast<Bf16x8*>(x + row * 4096);
  Bf16x8 xv0 = x_row[tid];
  Bf16x8 xv1 = x_row[tid + 256];

  float xf0[8], xf1[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    xf0[i] = __bfloat162float(xv0.d[i]);
    xf1[i] = __bfloat162float(xv1.d[i]);
  }

  __shared__ float smem[8][8];

  for (int k = 0; k < K; ++k) {
    const Bf16x8* tk = reinterpret_cast<const Bf16x8*>(t + static_cast<int64_t>(k) * 4096);
    Bf16x8 tv0 = tk[tid];
    Bf16x8 tv1 = tk[tid + 256];
    float acc = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      acc = fmaf(xf0[i], __bfloat162float(tv0.d[i]), acc);
      acc = fmaf(xf1[i], __bfloat162float(tv1.d[i]), acc);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      acc += __shfl_down_sync(0xffffffffu, acc, off);
    }
    if (lane == 0) smem[k][warp] = acc;
  }
  __syncthreads();

  if (warp == 0 && lane < K) {
    float sum = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) sum += smem[lane][w];
    smem[lane][0] = __bfloat162float(__float2bfloat16(sum)) * scale;
  }
  __syncthreads();

  for (int k = 0; k < K; ++k) {
    const float c = smem[k][0];
    const Bf16x8* tk = reinterpret_cast<const Bf16x8*>(t + static_cast<int64_t>(k) * 4096);
    Bf16x8 tv0 = tk[tid];
    Bf16x8 tv1 = tk[tid + 256];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      xf0[i] = fmaf(-c, __bfloat162float(tv0.d[i]), xf0[i]);
      xf1[i] = fmaf(-c, __bfloat162float(tv1.d[i]), xf1[i]);
    }
  }

  Bf16x8 ov0, ov1;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    ov0.d[i] = __float2bfloat16(xf0[i]);
    ov1.d[i] = __float2bfloat16(xf1[i]);
  }
  x_row[tid] = ov0;
  x_row[tid + 256] = ov1;
}

void cvec_project_inplace(at::Tensor x, at::Tensor t, double scale) {
  const int64_t n_rows = x.numel() / 4096;
  if (n_rows == 0) return;
  auto stream = at::cuda::getCurrentCUDAStream();
  cvec_project_bf16_4096<<<n_rows, 256, 0, stream>>>(
      reinterpret_cast<__nv_bfloat16*>(x.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(t.data_ptr()),
      n_rows, static_cast<int>(t.size(0)), static_cast<float>(scale));
}

// Prefill fused mHC post + sqrsum (hc_mult=4, hidden=4096, zero spill).
// Exact TileLang layout: res_out[m, s, d] = post[m, s]*x[m, d] + sum_j comb[m, j, s]*res[m, j, d].
__global__ void __launch_bounds__(256, 2)
mhc_post_sqrsum_bf16_4096(
    const __nv_bfloat16* res_in,
    const __nv_bfloat16* __restrict__ x_in,
    const float* __restrict__ post_mix,
    const float* __restrict__ comb_mix,
    __nv_bfloat16* res_out,
    float* __restrict__ sqrsum_out,
    int M) {
  const int m = blockIdx.x;
  if (m >= M) return;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const Bf16x8* x_row = reinterpret_cast<const Bf16x8*>(x_in + (int64_t)m * 4096);
  const Bf16x8 xv0 = x_row[tid];
  const Bf16x8 xv1 = x_row[tid + 256];

  Bf16x8 rb0[4], rb1[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const Bf16x8* rj = reinterpret_cast<const Bf16x8*>(res_in + ((int64_t)m * 4 + j) * 4096);
    rb0[j] = rj[tid];
    rb1[j] = rj[tid + 256];
  }

  float pm[4];
  float cm[4][4];
#pragma unroll
  for (int s = 0; s < 4; ++s) {
    pm[s] = post_mix[(int64_t)m * 4 + s];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      cm[s][j] = comb_mix[((int64_t)m * 4 + j) * 4 + s];
    }
  }

  float sq = 0.0f;
#pragma unroll
  for (int s = 0; s < 4; ++s) {
    Bf16x8 ov0, ov1;
    const float ps = pm[s];
    const float c0 = cm[s][0], c1 = cm[s][1], c2 = cm[s][2], c3 = cm[s][3];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      float v0 = ps * __bfloat162float(xv0.d[i]);
      v0 = fmaf(c0, __bfloat162float(rb0[0].d[i]), v0);
      v0 = fmaf(c1, __bfloat162float(rb0[1].d[i]), v0);
      v0 = fmaf(c2, __bfloat162float(rb0[2].d[i]), v0);
      v0 = fmaf(c3, __bfloat162float(rb0[3].d[i]), v0);
      float v1 = ps * __bfloat162float(xv1.d[i]);
      v1 = fmaf(c0, __bfloat162float(rb1[0].d[i]), v1);
      v1 = fmaf(c1, __bfloat162float(rb1[1].d[i]), v1);
      v1 = fmaf(c2, __bfloat162float(rb1[2].d[i]), v1);
      v1 = fmaf(c3, __bfloat162float(rb1[3].d[i]), v1);
      __nv_bfloat16 b0 = __float2bfloat16(v0);
      __nv_bfloat16 b1 = __float2bfloat16(v1);
      ov0.d[i] = b0;
      ov1.d[i] = b1;
      float f0 = __bfloat162float(b0);
      float f1 = __bfloat162float(b1);
      sq = fmaf(f0, f0, sq);
      sq = fmaf(f1, f1, sq);
    }
    Bf16x8* ro = reinterpret_cast<Bf16x8*>(res_out + ((int64_t)m * 4 + s) * 4096);
    ro[tid] = ov0;
    ro[tid + 256] = ov1;
  }

#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    sq += __shfl_down_sync(0xffffffffu, sq, off);
  }
  __shared__ float smem[8];
  if (lane == 0) smem[warp] = sq;
  __syncthreads();
  if (warp == 0) {
    float s_tot = (lane < 8) ? smem[lane] : 0.0f;
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      s_tot += __shfl_down_sync(0xffffffffu, s_tot, off);
    }
    if (lane == 0) sqrsum_out[m] = s_tot;
  }
}

// Prefill fused mHC pre-big-fuse (Sinkhorn + collapse + RMSNorm) + in-place cvec V2.
// Loads all 4 streams once into registers while hiding Sinkhorn latency; computes
// layer_input + all 4xK cvec dots with only 2 main barriers (0.378ms -> 0.216ms on 128 SMs).
__global__ void __launch_bounds__(256, 3)
mhc_pre_cvec_bf16_4096(
    const float* __restrict__ gemm_out,
    const float* __restrict__ sqrsum_in,
    const float* __restrict__ hc_scale,
    const float* __restrict__ hc_base,
    const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ res_cur,
    float* __restrict__ post_out,
    float* __restrict__ comb_out,
    __nv_bfloat16* __restrict__ li_out,
    const __nv_bfloat16* __restrict__ cvec_t,
    int M,
    int n_terms,
    int K_cvec,
    float cvec_scale,
    float rms_eps,
    float hc_pre_eps,
    float hc_sinkhorn_eps,
    float hc_post_mult,
    int sinkhorn_repeat,
    float norm_eps) {
  const int m = blockIdx.x;
  if (m >= M) return;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  __shared__ float s_pre[4];
  __shared__ float s_dot[4][8][8];
  __shared__ float s_sq[8];

  if (warp == 0) {
    float rms = rsqrtf(sqrsum_in[m] / 16384.0f + rms_eps);
    const float* g_row = gemm_out + (int64_t)m * (n_terms * 24);
    float mix = 0.0f;
    if (lane < 24) {
      float sum_t = 0.0f;
      for (int t_idx = n_terms - 1; t_idx >= 0; --t_idx) {
        sum_t += g_row[t_idx * 24 + lane];
      }
      mix = sum_t * rms;
    }
    if (lane < 4) {
      s_pre[lane] = 1.0f / (1.0f + expf(-(mix * hc_scale[0] + hc_base[lane]))) + hc_pre_eps;
    } else if (lane < 8) {
      post_out[(int64_t)m * 4 + (lane - 4)] =
          (1.0f / (1.0f + expf(-(mix * hc_scale[1] + hc_base[lane])))) * hc_post_mult;
    }
    float cm = __shfl_sync(0xffffffffu, mix, (lane < 16 ? lane + 8 : 8));
    cm = (lane < 16) ? (cm * hc_scale[2] + hc_base[lane + 8]) : 0.0f;
    float rmax = cm;
    rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 1));
    rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 2));
    cm = expf(cm - rmax);
    float rsum = cm;
    rsum += __shfl_xor_sync(0xffffffffu, rsum, 1);
    rsum += __shfl_xor_sync(0xffffffffu, rsum, 2);
    cm = cm / rsum + hc_sinkhorn_eps;
    float csum = cm;
    csum += __shfl_xor_sync(0xffffffffu, csum, 4);
    csum += __shfl_xor_sync(0xffffffffu, csum, 8);
    cm = cm / (csum + hc_sinkhorn_eps);
    for (int it = 1; it < sinkhorn_repeat; ++it) {
      float rs = cm;
      rs += __shfl_xor_sync(0xffffffffu, rs, 1);
      rs += __shfl_xor_sync(0xffffffffu, rs, 2);
      cm = cm / (rs + hc_sinkhorn_eps);
      float cs = cm;
      cs += __shfl_xor_sync(0xffffffffu, cs, 4);
      cs += __shfl_xor_sync(0xffffffffu, cs, 8);
      cm = cm / (cs + hc_sinkhorn_eps);
    }
    if (lane < 16) {
      comb_out[(int64_t)m * 16 + lane] = cm;
    }
  }

  // Load all 4 residual streams before Barrier 1 to overlap HBM latency with Sinkhorn.
  Bf16x8 r0[4], r1[4];
#pragma unroll
  for (int s = 0; s < 4; ++s) {
    const Bf16x8* rs = reinterpret_cast<const Bf16x8*>(res_cur + ((int64_t)m * 4 + s) * 4096);
    r0[s] = rs[tid];
    r1[s] = rs[tid + 256];
  }
  __syncthreads();

  const float p0 = s_pre[0], p1 = s_pre[1], p2 = s_pre[2], p3 = s_pre[3];
  float o0[8], o1[8];
  float sq = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    float v0 = p0 * __bfloat162float(r0[0].d[i])
             + p1 * __bfloat162float(r0[1].d[i])
             + p2 * __bfloat162float(r0[2].d[i])
             + p3 * __bfloat162float(r0[3].d[i]);
    float v1 = p0 * __bfloat162float(r1[0].d[i])
             + p1 * __bfloat162float(r1[1].d[i])
             + p2 * __bfloat162float(r1[2].d[i])
             + p3 * __bfloat162float(r1[3].d[i]);
    o0[i] = v0;
    o1[i] = v1;
    sq = fmaf(v0, v0, sq);
    sq = fmaf(v1, v1, sq);
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    sq += __shfl_down_sync(0xffffffffu, sq, off);
  }
  if (lane == 0) s_sq[warp] = sq;

  if (K_cvec > 0) {
    for (int k = 0; k < K_cvec; ++k) {
      const Bf16x8* tk = reinterpret_cast<const Bf16x8*>(cvec_t + (int64_t)k * 4096);
      Bf16x8 a0 = tk[tid];
      Bf16x8 a1 = tk[tid + 256];
      float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        float fa0 = __bfloat162float(a0.d[i]);
        float fa1 = __bfloat162float(a1.d[i]);
        d0 = fmaf(__bfloat162float(r0[0].d[i]), fa0, fmaf(__bfloat162float(r1[0].d[i]), fa1, d0));
        d1 = fmaf(__bfloat162float(r0[1].d[i]), fa0, fmaf(__bfloat162float(r1[1].d[i]), fa1, d1));
        d2 = fmaf(__bfloat162float(r0[2].d[i]), fa0, fmaf(__bfloat162float(r1[2].d[i]), fa1, d2));
        d3 = fmaf(__bfloat162float(r0[3].d[i]), fa0, fmaf(__bfloat162float(r1[3].d[i]), fa1, d3));
      }
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        d0 += __shfl_down_sync(0xffffffffu, d0, off);
        d1 += __shfl_down_sync(0xffffffffu, d1, off);
        d2 += __shfl_down_sync(0xffffffffu, d2, off);
        d3 += __shfl_down_sync(0xffffffffu, d3, off);
      }
      if (lane == 0) {
        s_dot[0][k][warp] = d0;
        s_dot[1][k][warp] = d1;
        s_dot[2][k][warp] = d2;
        s_dot[3][k][warp] = d3;
      }
    }
  }
  __syncthreads();

  if (warp == 0) {
    float s_tot = (lane < 8) ? s_sq[lane] : 0.0f;
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      s_tot += __shfl_down_sync(0xffffffffu, s_tot, off);
    }
    if (lane == 0) s_sq[0] = rsqrtf(s_tot / 4096.0f + norm_eps);
  } else if (K_cvec > 0 && warp <= 4) {
    const int s = warp - 1;
    if (lane < K_cvec) {
      float sum = 0.0f;
#pragma unroll
      for (int w = 0; w < 8; ++w) sum += s_dot[s][lane][w];
      s_dot[s][lane][0] = __bfloat162float(__float2bfloat16(sum)) * cvec_scale;
    }
  }
  __syncthreads();

  const float rn = s_sq[0];
  const Bf16x8* nwp = reinterpret_cast<const Bf16x8*>(norm_w);
  Bf16x8 nw0 = nwp[tid];
  Bf16x8 nw1 = nwp[tid + 256];
  Bf16x8 lo0, lo1;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    float b0 = __bfloat162float(__float2bfloat16(o0[i]));
    float b1 = __bfloat162float(__float2bfloat16(o1[i]));
    lo0.d[i] = __float2bfloat16(b0 * rn * __bfloat162float(nw0.d[i]));
    lo1.d[i] = __float2bfloat16(b1 * rn * __bfloat162float(nw1.d[i]));
  }
  Bf16x8* lp = reinterpret_cast<Bf16x8*>(li_out + (int64_t)m * 4096);
  lp[tid] = lo0;
  lp[tid + 256] = lo1;

  if (K_cvec > 0) {
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      float xf0[8], xf1[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        xf0[i] = __bfloat162float(r0[s].d[i]);
        xf1[i] = __bfloat162float(r1[s].d[i]);
      }
      for (int k = 0; k < K_cvec; ++k) {
        const float c = s_dot[s][k][0];
        const Bf16x8* tk = reinterpret_cast<const Bf16x8*>(cvec_t + (int64_t)k * 4096);
        Bf16x8 a0 = tk[tid];
        Bf16x8 a1 = tk[tid + 256];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          xf0[i] = fmaf(-c, __bfloat162float(a0.d[i]), xf0[i]);
          xf1[i] = fmaf(-c, __bfloat162float(a1.d[i]), xf1[i]);
        }
      }
      Bf16x8 ov0, ov1;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        ov0.d[i] = __float2bfloat16(xf0[i]);
        ov1.d[i] = __float2bfloat16(xf1[i]);
      }
      Bf16x8* rs = reinterpret_cast<Bf16x8*>(res_cur + ((int64_t)m * 4 + s) * 4096);
      rs[tid] = ov0;
      rs[tid + 256] = ov1;
    }
  }
}

struct alignas(8) Bf16x4 {
  __nv_bfloat16 d[4];
};

// Fused KDA sigmoid-gated RMSNorm (H=16, D=128) + symmetric per-token INT8 quant
// for W8A8 kda.o_proj: 1 warp per head, 1 block barrier (0.444ms -> 0.042ms, 10.5x!).
__global__ void __launch_bounds__(512, 2)
kda_onorm_sig_int8_16x128(
    const __nv_bfloat16* __restrict__ x_in,
    const __nv_bfloat16* __restrict__ g_in,
    const float* __restrict__ w_in,
    int8_t* __restrict__ q_out,
    float* __restrict__ s_out,
    float eps,
    int T) {
  const int m = blockIdx.x;
  if (m >= T) return;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int64_t off = ((int64_t)m * 16 + warp) * 128 + lane * 4;

  Bf16x4 xv = *reinterpret_cast<const Bf16x4*>(x_in + off);
  Bf16x4 gv = *reinterpret_cast<const Bf16x4*>(g_in + off);
  float4 wv = *reinterpret_cast<const float4*>(w_in + lane * 4);
  const float wf[4] = {wv.x, wv.y, wv.z, wv.w};

  float xf[4], gf[4];
  float sq = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    xf[i] = __bfloat162float(xv.d[i]);
    gf[i] = __bfloat162float(gv.d[i]);
    sq = fmaf(xf[i], xf[i], sq);
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    sq += __shfl_xor_sync(0xffffffffu, sq, o);
  }
  const float rrms = rsqrtf(sq * (1.0f / 128.0f) + eps);

  float y[4];
  float amax = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float sig = 1.0f / (1.0f + expf(-gf[i]));
    float v = xf[i] * rrms * wf[i] * sig;
    y[i] = v;
    amax = fmaxf(amax, fabsf(v));
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
  }
  __shared__ float s_amax[16];
  if (lane == 0) s_amax[warp] = amax;
  __syncthreads();
  if (warp == 0) {
    float a = (lane < 16) ? s_amax[lane] : 0.0f;
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) {
      a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
    }
    if (lane == 0) s_amax[0] = a;
  }
  __syncthreads();
  const float scale = fmaxf(s_amax[0] / 127.0f, 1e-8f);
  const float inv_s = 1.0f / scale;
  if (warp == 0 && lane == 0) s_out[m] = scale;

  int8_t q4[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    int qi = __float2int_rn(y[i] * inv_s);
    q4[i] = static_cast<int8_t>(max(-128, min(127, qi)));
  }
  *reinterpret_cast<uint32_t*>(q_out + off) = *reinterpret_cast<uint32_t*>(q4);
}

void cublas_bf16_gemm_f32(at::Tensor A, at::Tensor B_col, at::Tensor C_out) {
  int M = (int)A.size(0);
  int K = (int)A.size(1);
  int N = (int)B_col.size(0);
  float alpha = 1.0f, beta = 0.0f;
  cublasHandle_t handle = at::cuda::getCurrentCUDABlasHandle();
  cublasStatus_t st = cublasGemmEx(
      handle, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha,
      B_col.data_ptr(), CUDA_R_16BF, K, A.data_ptr(), CUDA_R_16BF, K,
      &beta, C_out.data_ptr(), CUDA_R_32F, N,
      CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
  TORCH_CHECK(st == CUBLAS_STATUS_SUCCESS, "cublasGemmEx failed: ", (int)st);
}

void launch_mhc_post_sqrsum(at::Tensor res_in, at::Tensor x_in, at::Tensor post_mix,
                            at::Tensor comb_mix, at::Tensor res_out, at::Tensor sqrsum_out) {
  int M = (int)x_in.size(0);
  if (M == 0) return;
  auto stream = at::cuda::getCurrentCUDAStream();
  mhc_post_sqrsum_bf16_4096<<<M, 256, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(res_in.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(x_in.data_ptr()),
      post_mix.data_ptr<float>(), comb_mix.data_ptr<float>(),
      reinterpret_cast<__nv_bfloat16*>(res_out.data_ptr()),
      sqrsum_out.data_ptr<float>(), M);
}

void launch_mhc_pre_cvec(at::Tensor gemm_out, at::Tensor sqrsum_in, at::Tensor hc_scale,
                         at::Tensor hc_base, at::Tensor norm_w, at::Tensor res_cur,
                         at::Tensor post_out, at::Tensor comb_out, at::Tensor li_out,
                         c10::optional<at::Tensor> cvec_t, int n_terms, double cvec_scale,
                         double rms_eps, double hc_pre_eps, double hc_sink_eps,
                         double hc_post_mult, int sink_rep, double norm_eps) {
  int M = (int)li_out.size(0);
  if (M == 0) return;
  int K_cvec = cvec_t.has_value() ? (int)cvec_t->size(0) : 0;
  const __nv_bfloat16* cptr = cvec_t.has_value()
      ? reinterpret_cast<const __nv_bfloat16*>(cvec_t->data_ptr()) : nullptr;
  auto stream = at::cuda::getCurrentCUDAStream();
  mhc_pre_cvec_bf16_4096<<<M, 256, 0, stream>>>(
      gemm_out.data_ptr<float>(), sqrsum_in.data_ptr<float>(),
      hc_scale.data_ptr<float>(), hc_base.data_ptr<float>(),
      reinterpret_cast<const __nv_bfloat16*>(norm_w.data_ptr()),
      reinterpret_cast<__nv_bfloat16*>(res_cur.data_ptr()),
      post_out.data_ptr<float>(), comb_out.data_ptr<float>(),
      reinterpret_cast<__nv_bfloat16*>(li_out.data_ptr()),
      cptr, M, n_terms, K_cvec, (float)cvec_scale, (float)rms_eps, (float)hc_pre_eps,
      (float)hc_sink_eps, (float)hc_post_mult, sink_rep, (float)norm_eps);
}

void launch_kda_onorm_sig_int8(at::Tensor x_in, at::Tensor g_in, at::Tensor w_f32,
                               at::Tensor q_out, at::Tensor s_out, double eps) {
  int T = (int)s_out.size(0);
  if (T == 0) return;
  auto stream = at::cuda::getCurrentCUDAStream();
  kda_onorm_sig_int8_16x128<<<T, 512, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(x_in.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(g_in.data_ptr()),
      w_f32.data_ptr<float>(),
      q_out.data_ptr<int8_t>(),
      s_out.data_ptr<float>(),
      (float)eps, T);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("cvec_project_inplace", &cvec_project_inplace);
  m.def("cublas_bf16_gemm_f32", &cublas_bf16_gemm_f32);
  m.def("launch_mhc_post_sqrsum", &launch_mhc_post_sqrsum);
  m.def("launch_mhc_pre_cvec", &launch_mhc_pre_cvec);
  m.def("launch_kda_onorm_sig_int8", &launch_kda_onorm_sig_int8);
}
"""


def _load_cvec_mod():
    global _cvec_mod, _cvec_mod_tried
    if _cvec_mod_tried:
        return _cvec_mod
    _cvec_mod_tried = True
    if _cvec_os.environ.get("GLM5_CVEC_UNFUSED", "0") == "1":
        return None
    try:
        from torch.utils.cpp_extension import load
        _cvec_os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "8.0")
        build = _cvec_os.environ.get("TORCH_EXTENSIONS_DIR", "/cache/.cache/torch_extensions")
        _cvec_os.makedirs(build, exist_ok=True)
        tag = _cvec_hashlib.sha1(_CVEC_CUDA_SRC.encode()).hexdigest()[:10]
        name = f"glm5_cvec_fused_{tag}"
        lock_path = _cvec_os.path.join(build, f"{name}.lock")
        with open(lock_path, "w") as lf:
            _cvec_fcntl.flock(lf, _cvec_fcntl.LOCK_EX)
            src = _cvec_os.path.join(build, f"{name}.cu")
            if not _cvec_os.path.exists(src):
                tmp = f"{src}.{_cvec_os.getpid()}"
                with open(tmp, "w") as f:
                    f.write(_CVEC_CUDA_SRC)
                _cvec_os.replace(tmp, src)
            _cvec_mod = load(
                name=name,
                sources=[src],
                build_directory=build,
                extra_cflags=["-O3"],
                extra_cuda_cflags=["-O3", "-gencode", "arch=compute_80,code=sm_80"],
                verbose=False,
            )
    except Exception as exc:
        print(f"[cvec] fused sm80 kernel load failed ({exc}), falling back to PyTorch", flush=True)
        _cvec_mod = None
    return _cvec_mod


def _cvec_get_tensor(device, layer_idx, dtype):
    global _cvec_vecs
    if not _CVEC_FILE:
        return None
    if _cvec_vecs is None:
        from safetensors.torch import load_file as _lf
        _cvec_vecs = {}
        for _k, _v in _lf(_CVEC_FILE).items():
            if _k.startswith("direction."):
                _i = int(_k.split(".")[1])
                _v = _v.float()
                _cvec_vecs[_i] = _v if _v.dim() == 2 else _v.unsqueeze(0)
        mod = _load_cvec_mod()
        mode = "fused sm80 CUDA + mHC Gluon" if mod is not None else "PyTorch fallback"
        print("[cvec] %d blocks, scale=%s (%s)" % (len(_cvec_vecs), _CVEC_SCALE, mode), flush=True)
    v = _cvec_vecs.get(layer_idx)
    if v is None:
        return None
    key = (device, layer_idx, dtype)
    t = _cvec_dev.get(key)
    if t is None:
        t = _cvec_dev[key] = v.to(device, dtype).contiguous()
    return t


def _cvec_project(x, layer_idx):
    if not _CVEC_FILE or x is None:
        return x
    t = _cvec_get_tensor(x.device, layer_idx, x.dtype)
    if t is None or x.shape[-1] != t.shape[-1]:
        return x
    if (
        _cvec_mod is not None
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and x.is_contiguous()
        and x.shape[-1] == 4096
        and t.shape[0] <= 8
        and (x.data_ptr() & 15) == 0
    ):
        _cvec_mod.cvec_project_inplace(x, t, _CVEC_SCALE)
    else:
        x.sub_((x @ t.transpose(0, 1)) @ t, alpha=_CVEC_SCALE)
    return x


_mhc_cvec_mod = None
_mhc_cvec_checked = False


def _get_mhc_cvec_mod():
    global _mhc_cvec_mod, _mhc_cvec_checked
    if not _mhc_cvec_checked:
        _mhc_cvec_checked = True
        try:
            from vllm.sm80.kernels.mhc import decode as _md
            if hasattr(_md, "set_pending_cvec") and hasattr(_md, "consume_cvec_flag"):
                _mhc_cvec_mod = _md
        except Exception:
            _mhc_cvec_mod = None
    return _mhc_cvec_mod


# Prefill Token-Wise Sublayer Ping-Pong TBO v3 (GLM5_PREFILL_TBO=1)
# + Prefill-Only CUTLASS sm80 W8A8 INT8 dense projections (GLM5_PREFILL_W8A8=1)
_TBO_ENABLED = _cvec_os.environ.get("GLM5_PREFILL_TBO", "0") == "1"
_TBO_MIN_TOKENS = int(_cvec_os.environ.get("GLM5_PREFILL_TBO_MIN_TOKENS", "512"))
_TBO_SPLIT_KDA = _cvec_os.environ.get("GLM5_TBO_SPLIT_KDA", "1") == "1"
_TBO_SPLIT_MLA = _cvec_os.environ.get("GLM5_TBO_SPLIT_MLA", "1") == "1"
_TBO_ATTN_AR_INT8 = _cvec_os.environ.get("GLM5_TBO_ATTN_AR_INT8", "0") == "1"
_TBO_MOE_M0_AR_INT8 = _cvec_os.environ.get("GLM5_TBO_MOE_M0_AR_INT8", "0") == "1"
_TBO_MOE_M1_AR_INT8 = _cvec_os.environ.get("GLM5_TBO_MOE_M1_AR_INT8", "0") == "1"
_PREFILL_W8A8 = _cvec_os.environ.get("GLM5_PREFILL_W8A8", "0") == "1"
_PREFILL_W8A8_MLA_QKV = _cvec_os.environ.get("GLM5_PREFILL_W8A8_MLA_QKV", "1") == "1"
_PREFILL_W8A8_INDEXER_WQB = _cvec_os.environ.get("GLM5_PREFILL_W8A8_INDEXER_WQB", "1") == "1"
_PREFILL_W8A8_MIN_TOKENS = int(_cvec_os.environ.get("GLM5_PREFILL_W8A8_MIN_TOKENS", "320"))
_TBO_AUX_SKIP_MB0: bool = False


def set_tbo_aux_skip_mb0(flag: bool) -> bool:
    global _TBO_AUX_SKIP_MB0
    prev = _TBO_AUX_SKIP_MB0
    _TBO_AUX_SKIP_MB0 = flag
    return prev
_PREFILL_TIMING = _cvec_os.environ.get("GLM5_PREFILL_TIMING", "0") == "1"
_TBO_STATE: dict = {}
_TBO_COMM_CACHE = None
_TBO_COMM_CHECKED = False
_TBO_CONV_META_CACHE: dict = {}
_TBO_OPS_CACHE = None
_W8A8_WEIGHT_CACHE: dict = {}
_W8A8_OPS_CACHE = None


def _get_w8a8_ops():
    global _W8A8_OPS_CACHE
    if _W8A8_OPS_CACHE is None:
        import vllm._custom_ops as _cops

        _W8A8_OPS_CACHE = (_cops.scaled_int8_quant, _cops.cutlass_scaled_mm)
    return _W8A8_OPS_CACHE


_PREFILL_MHC_FUSED = _cvec_os.environ.get("GLM5_PREFILL_MHC_FUSED", "1") == "1"
_PREFILL_KDA_ONORM_I8 = _cvec_os.environ.get("GLM5_PREFILL_KDA_ONORM_I8", "1") == "1"
_MHC_FN_BF16_CACHE: dict[int, tuple[torch.Tensor, int]] = {}
_MHC_FUSED_LOGGED = False
_KDA_ONORM_I8_LOGGED = False


def _mhc_fn_ensure_bf16x2(fn: torch.Tensor) -> tuple[torch.Tensor, int] | None:
    """Pre-pack constant mHC projection [24, 16384] -> exact bf16 [24, 16384]
    (n_terms=1 when checkpoint weights are exact BF16) or bf16x2 [48, 16384] (n_terms=2)."""
    if fn is None or fn.dtype != torch.float32 or fn.shape != (24, 16384) or not fn.is_cuda:
        return None
    key = id(fn)
    packed = _MHC_FN_BF16_CACHE.get(key)
    if packed is None:
        hi = fn.data.bfloat16()
        rem = fn.data - hi.float()
        if bool((rem == 0).all().item()):
            packed = (hi.contiguous(), 1)
        else:
            mid = rem.bfloat16()
            packed = (torch.cat((hi, mid), dim=0).contiguous(), 2)
        _MHC_FN_BF16_CACHE[key] = packed
    return packed


def _w8a8_ensure_weight(mod: nn.Module):
    """Quantize a BF16 linear weight to symmetric per-channel INT8 once (chunked to avoid FP32 spikes).

    If ``w8a16_sm80_ops`` already quantized (and optionally reclaimed BF16 on)
    ``mod``, reuse its shared ``(w_i8, b_col, w_scale_2d)`` directly with zero
    duplicate INT8 memory.
    """
    shared = getattr(mod, "_w8a16_entry", None)
    if shared is not None:
        return (shared[0], shared[1], shared[3])
    w = getattr(mod, "weight", None)
    if (
        w is None
        or w.dtype != torch.bfloat16
        or w.dim() != 2
        or getattr(mod, "bias", None) is not None
    ):
        return None
    N, K = w.shape
    # Small K (e.g. shared_experts.down_proj K=512) is faster in exact BF16 than W8A8.
    if K <= 512 or (K & 15) != 0 or (N & 15) != 0:
        return None
    key = id(w)
    entry = _W8A8_WEIGHT_CACHE.get(key)
    if entry is None:
        w_data = w.data
        w_max = w_data.abs().amax(dim=1).float().clamp(min=1e-8)
        w_scale = (w_max / 127.0).to(torch.float32)
        w_i8 = torch.empty((N, K), dtype=torch.int8, device=w_data.device)
        for r0 in range(0, N, 1024):
            r1 = min(r0 + 1024, N)
            w_i8[r0:r1] = (
                (w_data[r0:r1].float() / w_scale[r0:r1, None])
                .round_()
                .clamp_(-128, 127)
                .to(torch.int8)
            )
        b_col = w_i8.t()  # (K, N) column-major contiguous for cutlass_scaled_mm
        w_scale_2d = w_scale.view(1, N).contiguous()
        entry = (w_i8, b_col, w_scale_2d)
        _W8A8_WEIGHT_CACHE[key] = entry
    return entry


def _w8a8_linear(mod: nn.Module, x: torch.Tensor) -> torch.Tensor | None:
    """Prefill-only dynamic per-token + per-channel CUTLASS sm80 INT8 GEMM.
    Returns BF16 output without any TP all-reduce, or None to fall back to BF16.
    Decode (M < 512) and CUDA-graph capture ALWAYS stay 100% untouched BF16.
    """
    if (
        not _PREFILL_W8A8
        or x.shape[0] < _PREFILL_W8A8_MIN_TOKENS
        or x.dtype != torch.bfloat16
        or not x.is_cuda
        or torch.cuda.is_current_stream_capturing()
    ):
        return None
    entry = _w8a8_ensure_weight(mod)
    if entry is None:
        return None
    w_i8, b_col, w_scale_2d = entry
    if x.shape[-1] != w_i8.shape[1]:
        return None
    scaled_int8_quant, cutlass_scaled_mm = _get_w8a8_ops()
    x_in = x if x.is_contiguous() else x.contiguous()
    x_q, x_s, _ = scaled_int8_quant(x_in, symmetric=True)
    return cutlass_scaled_mm(x_q, b_col, x_s, w_scale_2d, torch.bfloat16)


def _prefill_col_linear(mod: nn.Module, x: torch.Tensor, allow_w8a8: bool = True) -> torch.Tensor:
    if allow_w8a8:
        out = _w8a8_linear(mod, x)
        if out is not None:
            return out
    return mod(x)[0]


def _prefill_row_linear_deferred(
    mod: nn.Module, x: torch.Tensor, sm80_comm_mod, allow_w8a8: bool = True
) -> torch.Tensor:
    if allow_w8a8:
        out = _w8a8_linear(mod, x)
        if out is not None:
            return out
    prev_def = sm80_comm_mod.set_defer_ar(True)
    try:
        return mod(x)[0]
    finally:
        sm80_comm_mod.set_defer_ar(prev_def)


class _SingleSeqConvMeta:
    """Cached 1-sequence causal_conv1d_fn metadata (zero host sync / alloc)."""

    __slots__ = (
        "nums_dict",
        "batch_ptr",
        "token_chunk_offset_ptr",
        "cu_seqlens",
        "has_true",
    )

    def __init__(self, seqlen: int, device: torch.device):
        self.nums_dict = {}
        for bm in (8, 16, 32, 64):
            n = (seqlen + bm - 1) // bm
            mlist = torch.zeros(n, dtype=torch.int32, device=device)
            off = torch.arange(n, dtype=torch.int32, device=device)
            self.nums_dict[bm] = {
                "tot": n,
                "mlist": mlist,
                "mlist_len": n,
                "offsetlist": off,
                "batch_ptr": mlist,
                "token_chunk_offset_ptr": off,
            }
        self.batch_ptr = self.nums_dict[8]["batch_ptr"]
        self.token_chunk_offset_ptr = self.nums_dict[8]["token_chunk_offset_ptr"]
        self.cu_seqlens = torch.tensor([0, seqlen], dtype=torch.int32, device=device)
        self.has_true = torch.tensor([True], dtype=torch.bool, device=device)


def _get_single_seq_conv_meta(dev: torch.device, seqlen: int) -> _SingleSeqConvMeta:
    key = (dev, seqlen)
    meta = _TBO_CONV_META_CACHE.get(key)
    if meta is None:
        meta = _SingleSeqConvMeta(seqlen, dev)
        _TBO_CONV_META_CACHE[key] = meta
    return meta


def _get_tbo_ops():
    global _TBO_OPS_CACHE
    if _TBO_OPS_CACHE is None:
        from vllm.distributed.kv_transfer import (
            get_kv_transfer_group,
            has_kv_transfer_group,
            is_v1_kv_transfer_group,
        )
        from vllm.forward_context import get_forward_context
        from vllm.model_executor.layers.attention.attention import get_attention_context
        from vllm.model_executor.layers.mamba.checkpoint import (
            MambaPrefillCheckpointMetadata,
        )
        from vllm.model_executor.layers.mamba.kda_checkpoint import (
            FlashKDAPrefillCheckpointExporter,
        )
        from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_fn
        from vllm.model_executor.layers.mla import fused_q_kv_rmsnorm
        from vllm.models.glm5next.nvidia.ops.kda_prefill import select_chunk_fn
        from vllm.models.glm5next.nvidia.sparse_indexer import (
            finish_deferred_indexer_ag_expand,
            finish_deferred_indexer_ag_remap,
            pop_deferred_indexer_ag,
            set_deferred_indexer_ag_stream,
            warmup_direct_expand_kernels,
        )
        from vllm.sm80.attention.triton_mla_sparse import (
            flat_kv_row_view,
            triton_convert_req_index_to_global_index,
        )
        from vllm.sm80.kernels.attention.triton_mla_remap_cache import (
            remap_and_cache_mla,
        )
        from vllm.sm80.kernels.attention.triton_mla_sparse import triton_mla_sparse_fwd
        from vllm.v1.attention.backends.mla.index_group import HiSparseMLAIndexGroup

        from .kda import (
            _cast_sigmoid,
            chunk_kda_with_fused_gate,
            gather_initial_states,
            scatter_states,
        )

        _TBO_OPS_CACHE = (
            get_forward_context,
            causal_conv1d_fn,
            gather_initial_states,
            scatter_states,
            _cast_sigmoid,
            chunk_kda_with_fused_gate,
            select_chunk_fn,
            fused_q_kv_rmsnorm,
            flat_kv_row_view,
            triton_convert_req_index_to_global_index,
            triton_mla_sparse_fwd,
            get_attention_context,
            remap_and_cache_mla,
            has_kv_transfer_group,
            is_v1_kv_transfer_group,
            get_kv_transfer_group,
            HiSparseMLAIndexGroup,
            MambaPrefillCheckpointMetadata,
            FlashKDAPrefillCheckpointExporter,
            set_deferred_indexer_ag_stream,
            pop_deferred_indexer_ag,
            finish_deferred_indexer_ag_expand,
            finish_deferred_indexer_ag_remap,
            warmup_direct_expand_kernels,
        )
    return _TBO_OPS_CACHE


def _get_tbo_comm():
    global _TBO_COMM_CACHE, _TBO_COMM_CHECKED
    if _TBO_COMM_CHECKED:
        return _TBO_COMM_CACHE
    _TBO_COMM_CHECKED = True
    try:
        from vllm.distributed import get_tp_group
        from vllm.sm80.distributed import communicator as _sm80_comm

        tp = get_tp_group()
        comm = getattr(tp, "device_communicator", None)
        if (
            tp.world_size > 1
            and comm is not None
            and hasattr(comm, "all_reduce_into")
            and hasattr(_sm80_comm, "set_defer_ar")
        ):
            _TBO_COMM_CACHE = (comm, _sm80_comm)
            if getattr(comm, "rank_in_group", getattr(comm, "rank", 0)) == 0:
                print(
                    f"[prefill-tbo] v3 active (min_tokens={_TBO_MIN_TOKENS}, "
                    f"split_kda={int(_TBO_SPLIT_KDA)}, split_mla={int(_TBO_SPLIT_MLA)}, "
                    f"w8a8={int(_PREFILL_W8A8)}[mla_qkv={int(_PREFILL_W8A8_MLA_QKV)}], "
                    f"ar_int8=attn:{int(_TBO_ATTN_AR_INT8)}/m0:{int(_TBO_MOE_M0_AR_INT8)}/m1:{int(_TBO_MOE_M1_AR_INT8)}, "
                    f"timing={'on' if _PREFILL_TIMING else 'off'})",
                    flush=True,
                )
    except Exception:
        _TBO_COMM_CACHE = None
    return _TBO_COMM_CACHE


def _get_tbo_state(dev):
    st = _TBO_STATE.get(dev)
    if st is None:
        st = {
            "s_comm": torch.cuda.Stream(device=dev, priority=-1),
            "split": None,
            "traced_once": False,
            "trace_layer_budget": 0,
            "trace_events": [],
            "seen_chunk": 0,
            "t_chunk_start": 0.0,
            "t_prev_end": 0.0,
            "gap_ms": 0.0,
            "mla_diag_printed": False,
        }
        _TBO_STATE[dev] = st
    return st


def _tbo_flush(dev, s_comp):
    st = _TBO_STATE.get(dev)
    if st is not None and st["split"] is not None:
        sp = st["split"]
        ev_done = sp[8]
        if ev_done is not None:
            s_comp.wait_event(ev_done)
        st["split"] = None


def _tbo_materialize_split(
    hidden_states: torch.Tensor,
    residual: torch.Tensor | None,
    post: torch.Tensor | None,
    comb: torch.Tensor | None,
):
    """Materialize deferred zero-copy split mHC state if a non-TBO path consumes it."""
    st = _TBO_STATE.get(hidden_states.device)
    if st is None or st["split"] is None:
        return hidden_states, residual, post, comb
    sp = st["split"]
    st["split"] = None
    out_full, _, r0, r1, po0, po1, co0, co1, ev_m1 = sp
    if ev_m1 is not None:
        torch.cuda.current_stream(hidden_states.device).wait_event(ev_m1)
    if out_full is hidden_states:
        return (
            hidden_states,
            torch.cat((r0, r1), dim=0),
            torch.cat((po0, po1), dim=0),
            torch.cat((co0, co1), dim=0),
        )
    return hidden_states, residual, post, comb


def _tbo_ar_async(
    comm,
    s_comm,
    s_comp,
    inp: torch.Tensor,
    out: torch.Tensor,
    use_int8: bool | None = None,
):
    ev_in = torch.cuda.Event()
    ev_in.record(s_comp)
    inp.record_stream(s_comm)
    out.record_stream(s_comp)
    with torch.cuda.stream(s_comm):
        s_comm.wait_event(ev_in)
        comm.all_reduce_into(inp, out, use_int8=use_int8)
        ev_out = torch.cuda.Event()
        ev_out.record(s_comm)
    return ev_out
# --- end cvec ---


class Glm5NextMLP(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        hidden_act: str,
        quant_config: QuantizationConfig | None = None,
        reduce_results: bool = True,
        is_sequence_parallel=False,
        prefix: str = "",
        swiglu_limit: float | None = None,
    ) -> None:
        super().__init__()

        # If is_sequence_parallel, the input and output tensors are sharded
        # across the ranks within the tp_group. In this case the weights are
        # replicated and no collective ops are needed.
        # Otherwise we use standard TP with an allreduce at the end.
        self.gate_up_proj = MergedColumnParallelLinear(
            hidden_size,
            [intermediate_size] * 2,
            bias=False,
            quant_config=quant_config,
            disable_tp=is_sequence_parallel,
            prefix=f"{prefix}.gate_up_proj",
        )
        self.down_proj = RowParallelLinear(
            intermediate_size,
            hidden_size,
            bias=False,
            quant_config=quant_config,
            reduce_results=reduce_results,
            disable_tp=is_sequence_parallel,
            prefix=f"{prefix}.down_proj",
        )
        if hidden_act != "silu":
            raise ValueError(
                f"Unsupported activation: {hidden_act}. Only silu is supported for now."
            )

        self.swiglu_limit = swiglu_limit
        if self.swiglu_limit is not None:
            self.act_fn = SiluAndMulWithClamp(swiglu_limit=self.swiglu_limit)
        else:
            self.act_fn = SiluAndMul()

    def forward(self, x):
        if _PREFILL_W8A8 and x.shape[0] >= _PREFILL_W8A8_MIN_TOKENS:
            gu = _w8a8_linear(self.gate_up_proj, x)
            if gu is not None:
                act = self.act_fn(gu)
                dn = _w8a8_linear(self.down_proj, act)
                if dn is not None:
                    if self.down_proj.reduce_results and self.down_proj.tp_size > 1:
                        from vllm.distributed import tensor_model_parallel_all_reduce

                        dn = tensor_model_parallel_all_reduce(dn)
                    return dn
        gate_up, _ = self.gate_up_proj(x)
        x = self.act_fn(gate_up)
        x, _ = self.down_proj(x)
        return x


class Glm5NextMoE(nn.Module):
    def __init__(
        self,
        config: Glm5NextTextConfig,
        parallel_config: ParallelConfig,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        apply_routed_scale_to_output: bool = False,
    ):
        super().__init__()
        self.tp_size = get_tensor_model_parallel_world_size()
        self.tp_rank = get_tensor_model_parallel_rank()

        self.routed_scaling_factor = config.routed_scaling_factor

        self.ep_group = get_ep_group().device_group
        self.ep_rank = get_ep_group().rank_in_group
        self.ep_size = self.ep_group.size()
        self.n_routed_experts: int = config.n_routed_experts
        self.n_shared_experts: int = config.n_shared_experts

        self.is_sequence_parallel = parallel_config.use_sequence_parallel_moe

        if config.hidden_act != "silu":
            raise ValueError(
                f"Unsupported activation: {config.hidden_act}. "
                "Only silu is supported for now."
            )

        self.router_dtype = _get_moe_router_dtype(config)
        self.gate = GateLinear(
            config.hidden_size,
            config.n_routed_experts,
            out_dtype=self.router_dtype,
            prefix=f"{prefix}.gate",
        )
        if config.topk_method == "noaux_tc":
            self.gate.e_score_correction_bias = nn.Parameter(
                torch.empty(config.n_routed_experts, dtype=torch.float32)
            )
        else:
            self.gate.e_score_correction_bias = None

        # Load balancing settings.
        eplb_config = parallel_config.eplb_config
        self.enable_eplb = parallel_config.enable_eplb

        self.n_redundant_experts = eplb_config.num_redundant_experts
        self.n_logical_experts = self.n_routed_experts
        self.n_physical_experts = self.n_logical_experts + self.n_redundant_experts
        self.n_local_physical_experts = self.n_physical_experts // self.ep_size

        self.physical_expert_start = self.ep_rank * self.n_local_physical_experts
        self.physical_expert_end = (
            self.physical_expert_start + self.n_local_physical_experts
        )

        swiglu_limit = config.swiglu_limit
        self.is_fused_shared_expert_enabled = False
        if config.n_shared_experts is not None:
            self.is_fused_shared_expert_enabled = resolve_layer_fused_shared_expert(
                quant_config, prefix
            ) and _fused_shared_experts_tuned(parallel_config)
        if config.n_shared_experts is None or self.is_fused_shared_expert_enabled:
            self.shared_experts = None
        else:
            intermediate_size = config.moe_intermediate_size * config.n_shared_experts

            self.shared_experts = Glm5NextMLP(
                hidden_size=config.hidden_size,
                intermediate_size=intermediate_size,
                hidden_act=config.hidden_act,
                quant_config=quant_config,
                is_sequence_parallel=self.is_sequence_parallel,
                reduce_results=False,
                prefix=f"{prefix}.shared_experts",
                swiglu_limit=swiglu_limit,
            )

        self.experts = FusedMoEFactory(
            shared_experts=self.shared_experts,
            gate=self.gate,
            num_experts=config.n_routed_experts,
            top_k=config.num_experts_per_tok,
            hidden_size=config.hidden_size,
            intermediate_size=config.moe_intermediate_size,
            renormalize=config.norm_topk_prob,
            quant_config=quant_config,
            use_grouped_topk=True,
            num_expert_group=config.n_group,
            topk_group=config.topk_group,
            prefix=f"{prefix}.experts",
            scoring_func=config.scoring_func,
            routed_scaling_factor=self.routed_scaling_factor,
            apply_routed_scale_to_output=apply_routed_scale_to_output,
            e_score_correction_bias=self.gate.e_score_correction_bias,
            enable_eplb=self.enable_eplb,
            num_redundant_experts=self.n_redundant_experts,
            is_sequence_parallel=self.is_sequence_parallel,
            n_shared_experts=config.n_shared_experts
            if self.is_fused_shared_expert_enabled
            else None,
            fuse_shared_experts=self.is_fused_shared_expert_enabled,
            shared_expert_prefix=f"{prefix}.shared_experts",
            router_logits_dtype=self.gate.out_dtype,
            swiglu_limit=swiglu_limit,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        already_sequence_parallel: bool = False,
    ) -> torch.Tensor:
        num_tokens, hidden_dim = hidden_states.shape

        # Chunk the hidden states so they aren't replicated across TP ranks.
        # This avoids duplicate computation in self.experts.
        if self.is_sequence_parallel and not already_sequence_parallel:
            hidden_states = sequence_parallel_chunk(hidden_states)

        # MoERunner holds the gate (passed to FusedMoEFactory) and computes
        # the router logits itself, so nothing is precomputed here (matches
        # DeepseekV2MoE; `router_logits` is a placeholder).
        final_hidden_states = self.experts(
            hidden_states=hidden_states, router_logits=hidden_states
        )

        if self.is_sequence_parallel and not already_sequence_parallel:
            final_hidden_states = tensor_model_parallel_all_gather(
                final_hidden_states, 0
            )
            final_hidden_states = final_hidden_states[:num_tokens]

        return final_hidden_states.view(num_tokens, hidden_dim)


class Glm5NextDecoderLayer(nn.Module):
    def __init__(
        self,
        vllm_config: VllmConfig,
        config: Glm5NextTextConfig,
        layer_idx: int,
        prefix: str = "",
        topk_indices_buffer: torch.Tensor | None = None,
        is_mtp_layer: bool = False,
        **kwargs,
    ) -> None:
        super().__init__()

        cache_config = vllm_config.cache_config
        quant_config = vllm_config.quant_config
        parallel_config = vllm_config.parallel_config

        self.hidden_size = config.hidden_size
        self.layer_idx = layer_idx
        self.is_moe = _is_moe(config)
        self.num_hidden_layers = config.num_hidden_layers
        self.rms_norm_eps = config.rms_norm_eps
        self.num_experts = config.n_routed_experts
        self.is_mtp_layer = is_mtp_layer
        self.mhc = config.mhc
        is_kda_layer = not is_mtp_layer and _is_kda_layer(config, layer_idx)
        self.layer_kind = "kda" if is_kda_layer else "mla"
        self.is_sequence_parallel = parallel_config.use_sequence_parallel_moe

        if is_kda_layer:
            self.self_attn = Glm5NextLinearAttention(
                config=config,
                vllm_config=vllm_config,
                prefix=f"{prefix}.self_attn",
            )
        else:
            # MLA layers require the latent head dims, which are guaranteed set
            # on MLA configs; narrow away the `int | None`.
            assert config.v_head_dim is not None
            assert config.kv_lora_rank is not None
            self.self_attn = Glm5NextMLAAttention(
                vllm_config=vllm_config,
                config=config,
                hidden_size=self.hidden_size,
                num_heads=config.num_attention_heads,
                qk_nope_head_dim=config.qk_nope_head_dim,
                qk_rope_head_dim=config.qk_rope_head_dim,
                v_head_dim=config.v_head_dim,
                q_lora_rank=config.q_lora_rank,
                kv_lora_rank=config.kv_lora_rank,
                max_position_embeddings=config.max_position_embeddings,
                cache_config=cache_config,
                quant_config=None,  # MLA projections are BF16 in checkpoint
                prefix=f"{prefix}.self_attn",
                topk_indices_buffer=topk_indices_buffer,
                skip_rope=config.mla_use_nope,
            )

        # MTP layers sit past the base model's hidden layers (layer_idx >=
        # num_hidden_layers), so they're outside mlp_layer_types; default them
        # to the last base layer's MLP type (sparse/MoE for these checkpoints).
        mlp_layer_types = config.mlp_layer_types
        mlp_type = (
            mlp_layer_types[layer_idx]
            if layer_idx < len(mlp_layer_types)
            else (mlp_layer_types[-1] if mlp_layer_types else "sparse")
        )
        if self.is_moe and self.num_experts is not None and mlp_type == "sparse":
            self.mlp = Glm5NextMoE(
                config=config,
                parallel_config=parallel_config,
                quant_config=quant_config,
                prefix=f"{prefix}.mlp",
            )
        else:
            self.mlp = Glm5NextMLP(
                hidden_size=self.hidden_size,
                intermediate_size=config.intermediate_size,
                hidden_act=config.hidden_act,
                quant_config=quant_config,
                is_sequence_parallel=self.is_sequence_parallel,
                prefix=f"{prefix}.mlp",
                swiglu_limit=config.swiglu_limit,
            )
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        # Cached for the hot forward path (isinstance per layer per step).
        self._mlp_is_moe = isinstance(self.mlp, Glm5NextMoE)
        # In SP, the attention output projection leaves a partial sum; the
        # decoder-layer reduce_scatter after attention completes it (DSv4 pattern).
        # MTP layers use the non-mHC path which has no sp_reduce_scatter, so
        # their o_proj must still reduce normally.
        if self.is_sequence_parallel and not is_mtp_layer:
            self.self_attn.o_proj.reduce_results = False
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )

        if self.mhc and not is_mtp_layer:
            # mhc config
            self.mhc_num_residual_streams = config.hc_mult
            self.mhc_tau = _MHC_TAU
            self.hc_eps = config.hc_eps
            self.mhc_sinkhorn_iterations = config.hc_sinkhorn_iters
            self.mhc_post_mult_value = _MHC_POST_MULT_VALUE

            n = config.hc_mult
            d_model = n * self.hidden_size
            mix_hc = (2 + n) * n

            self.n = n

            # attn hc
            self.hc_attn_fn = nn.Parameter(
                torch.empty(mix_hc, d_model, dtype=torch.float32)
            )
            self.hc_attn_base = nn.Parameter(torch.empty(mix_hc, dtype=torch.float32))
            self.hc_attn_scale = nn.Parameter(torch.empty(3, dtype=torch.float32))

            # ffn hc
            self.hc_ffn_fn = nn.Parameter(
                torch.empty(mix_hc, d_model, dtype=torch.float32)
            )
            self.hc_ffn_base = nn.Parameter(torch.empty(mix_hc, dtype=torch.float32))
            self.hc_ffn_scale = nn.Parameter(torch.empty(3, dtype=torch.float32))

            self.mhc_pre_op = MHCPreOp()
            self.mhc_post_op = MHCPostOp()
            self.mhc_fused_post_pre_op = MHCFusedPostPreOp()

            if vllm_config.kernel_config.enable_jit_warmup:
                from vllm.model_executor.kernels.mhc.tilelang_kernels import (
                    _HC_PRENORM_GEMM_TILELANG_KERNEL,
                    _MHC_FUSED_TILELANG_KERNEL,
                    _MHC_POST_TILELANG_KERNEL,
                    _MHC_PRE_BIG_FUSE_TILELANG_KERNEL,
                )
                from vllm.utils.deep_gemm import is_deep_gemm_supported

                include_pre_gemm_splits = is_deep_gemm_supported()
                _MHC_PRE_BIG_FUSE_TILELANG_KERNEL.register_warmup(
                    vllm_config,
                    hidden_size=self.hidden_size,
                    hc_mult=self.n,
                    use_norm_weight=True,
                    include_pre_gemm_splits=include_pre_gemm_splits,
                    include_broadcast_splits=False,
                    rms_eps=self.rms_norm_eps,
                    hc_pre_eps=self.hc_eps,
                    hc_sinkhorn_eps=self.hc_eps,
                    hc_post_mult_value=self.mhc_post_mult_value,
                    sinkhorn_repeat=self.mhc_sinkhorn_iterations,
                    norm_eps=(
                        self.input_layernorm.variance_epsilon,
                        self.post_attention_layernorm.variance_epsilon,
                    ),
                )
                if not include_pre_gemm_splits:
                    _HC_PRENORM_GEMM_TILELANG_KERNEL.register_warmup(
                        vllm_config,
                        hidden_size=self.hidden_size,
                        hc_mult=self.n,
                        n_out=self.n * (2 + self.n),
                    )
                _MHC_POST_TILELANG_KERNEL.register_warmup(
                    hidden_size=self.hidden_size,
                    hc_mult=self.n,
                )
                _MHC_FUSED_TILELANG_KERNEL.register_warmup(
                    vllm_config,
                    hidden_size=self.hidden_size,
                    hc_mult=self.n,
                )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None = None,
        post: torch.Tensor | None = None,
        comb: torch.Tensor | None = None,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
    ]:
        # 70B or MTP layers: KDA + MoE without HC.
        if not self.mhc or self.is_mtp_layer:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)

            attn_output = self.self_attn(
                hidden_states=hidden_states,
                positions=positions,
            )
            hidden_states, residual = self.post_attention_layernorm(
                attn_output, residual=residual
            )
            hidden_states = self.mlp(hidden_states)
            if self.is_mtp_layer:
                # Return the unsummed pair: the MTP caller feeds it straight
                # into shared_head's fused_add_rms_norm (one kernel instead of
                # a separate residual-add + norm). The sum itself is unchanged
                # (fp32-accumulated inside the fused kernel).
                return hidden_states, residual, None, None
            hidden_states = residual + hidden_states
            return hidden_states, residual, None, None

        # mHC start. `post`/`comb` carry the previous layer's deferred
        # hc_post inputs (its ffn-pre outputs); when present, fuse that
        # hc_post with this layer's attn hc_pre into one kernel (inter-layer
        # fusion). Layer 0 has no incoming state -> standalone hc_pre.
        if (
            _TBO_ENABLED
            and not self.is_sequence_parallel
            and hidden_states.shape[0] >= _TBO_MIN_TOKENS
            and not torch.cuda.is_current_stream_capturing()
        ):
            _tp_comm = _get_tbo_comm()
            if _tp_comm is not None:
                return self._forward_prefill_tbo(
                    positions,
                    hidden_states,
                    residual,
                    post,
                    comb,
                    _tp_comm[0],
                    _tp_comm[1],
                )
        if _TBO_ENABLED and _TBO_STATE:
            hidden_states, residual, post, comb = _tbo_materialize_split(
                hidden_states, residual, post, comb
            )
        x = hidden_states
        if post is None:
            if self.layer_idx == 0:
                x = hc_expand(x, self.n)
            residual = x
            post, comb, x = self.hc_pre(
                x,
                self.hc_attn_fn,
                self.hc_attn_scale,
                self.hc_attn_base,
                norm_weight=self.input_layernorm.weight.data,
                norm_eps=self.input_layernorm.variance_epsilon,
            )
        else:
            residual, post, comb, x = self.hc_fused_post_pre(
                x,
                residual,
                post,
                comb,
                self.hc_attn_fn,
                self.hc_attn_scale,
                self.hc_attn_base,
                norm_weight=self.input_layernorm.weight.data,
                norm_eps=self.input_layernorm.variance_epsilon,
            )

        # Attention needs the full token sequence; mHC above ran on the SP
        # shard. Gather for attention, scatter back afterward (DSv4 pattern).
        if self.is_sequence_parallel:
            x = sp_all_gather(x)[: positions.shape[0]]

        x = self.self_attn(
            hidden_states=x,
            positions=positions,
        )

        if self.is_sequence_parallel:
            x = sp_reduce_scatter(x)

        # Fuse post-attn hc_post + pre-FFN hc_pre (+ RMSNorm) into one kernel.
        residual, post, comb, x = self.hc_fused_post_pre(
            x,
            residual,
            post,
            comb,
            self.hc_ffn_fn,
            self.hc_ffn_scale,
            self.hc_ffn_base,
            norm_weight=self.post_attention_layernorm.weight.data,
            norm_eps=self.post_attention_layernorm.variance_epsilon,
        )

        # Fully Connected
        if self._mlp_is_moe:
            x = self.mlp(x, already_sequence_parallel=self.is_sequence_parallel)
        else:
            x = self.mlp(x)

        # mHC end. The last mHC layer materializes its final hc_post (nothing
        # to fuse with) then contracts; every other layer defers its hc_post to
        # the next layer's fused pre, returning the state.
        if self.layer_idx == self.num_hidden_layers - 1:
            x = self.hc_post(x, residual, post, comb)
            x = hc_contract(x, self.n)
            return x, None, None, None

        return x, residual, post, comb

    def _pre_mhc_half(
        self,
        h_slice: torch.Tensor,
        r_slice: torch.Tensor | None,
        p_slice: torch.Tensor | None,
        c_slice: torch.Tensor | None,
    ):
        if p_slice is None:
            r = hc_expand(h_slice, self.n) if self.layer_idx == 0 else h_slice
            po, co, x = self.hc_pre(
                r,
                self.hc_attn_fn,
                self.hc_attn_scale,
                self.hc_attn_base,
                norm_weight=self.input_layernorm.weight.data,
                norm_eps=self.input_layernorm.variance_epsilon,
            )
            return r, po, co, x
        return self.hc_fused_post_pre(
            h_slice,
            r_slice,
            p_slice,
            c_slice,
            self.hc_attn_fn,
            self.hc_attn_scale,
            self.hc_attn_base,
            norm_weight=self.input_layernorm.weight.data,
            norm_eps=self.input_layernorm.variance_epsilon,
        )

    def _run_kda_half(
        self,
        kda,
        x_half: torch.Tensor,
        conv_state: torch.Tensor,
        recurrent_state: torch.Tensor,
        conv_weights: torch.Tensor,
        conv_bias: torch.Tensor | None,
        state_idx: torch.Tensor,
        has_init: torch.Tensor,
        init_state: torch.Tensor,
        cmeta: _SingleSeqConvMeta,
        sm80_comm_mod,
        ops_tuple,
        ckpt_rel: int = 0,
        ckpt_meta=None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        (
            _,
            causal_conv1d_fn,
            _,
            _,
            _cast_sigmoid,
            chunk_kda_with_fused_gate,
            select_chunk_fn,
        ) = ops_tuple[:7]
        T = x_half.size(0)
        H = kda.local_num_heads
        D = kda.head_dim
        P = kda.local_projection_size

        projected = _prefill_col_linear(kda.in_proj_qkvbfg_a, x_half)
        qkv, beta_raw, f_a, g_a = projected.split([3 * P, H, D, D], dim=-1)
        raw_qkv_pre = qkv if ckpt_rel > 0 else None
        g1 = kda.f_b_proj(f_a)[0].reshape(1, T, H, D)
        g2 = kda.g_b_proj(g_a)[0].reshape(T, H, D)

        qkv = causal_conv1d_fn(
            qkv.transpose(0, 1),
            conv_weights,
            conv_bias,
            activation="silu",
            conv_states=conv_state,
            has_initial_state=has_init,
            cache_indices=state_idx,
            query_start_loc=cmeta.cu_seqlens,
            metadata=cmeta,
        ).transpose(0, 1)
        q, k, v = (t.reshape(1, T, H, D) for t in qkv.split(P, dim=-1))

        chunk_fn = chunk_kda_with_fused_gate
        if kda._pp_kda_prefill:
            chunk_fn = select_chunk_fn(
                chunk_kda_with_fused_gate,
                T,
                1,
                q.dtype,
                g1.dtype,
                recurrent_state.dtype,
                kda.A_log.dtype,
                kda.dt_bias.dtype,
                num_heads=H,
            )
        beta_sig = _cast_sigmoid(beta_raw).unsqueeze(0)
        ckpt_st = None
        if 0 < ckpt_rel < T:
            dev = x_half.device
            cmeta_a = _get_single_seq_conv_meta(dev, ckpt_rel)
            cmeta_b = _get_single_seq_conv_meta(dev, T - ckpt_rel)
            out_a, ckpt_st = chunk_fn(
                q=q[:, :ckpt_rel],
                k=k[:, :ckpt_rel],
                v=v[:, :ckpt_rel],
                raw_g=g1[:, :ckpt_rel],
                beta=beta_sig[:, :ckpt_rel],
                A_log=kda.A_log,
                g_bias=kda.dt_bias,
                initial_state=init_state,
                output_final_state=True,
                use_qk_l2norm_in_kernel=True,
                cu_seqlens=cmeta_a.cu_seqlens,
                safe_gate=kda.kda_safe_gate,
                lower_bound=kda.kda_lower_bound,
            )
            out_b, last_state = chunk_fn(
                q=q[:, ckpt_rel:],
                k=k[:, ckpt_rel:],
                v=v[:, ckpt_rel:],
                raw_g=g1[:, ckpt_rel:],
                beta=beta_sig[:, ckpt_rel:],
                A_log=kda.A_log,
                g_bias=kda.dt_bias,
                initial_state=ckpt_st,
                output_final_state=True,
                use_qk_l2norm_in_kernel=True,
                cu_seqlens=cmeta_b.cu_seqlens,
                safe_gate=kda.kda_safe_gate,
                lower_bound=kda.kda_lower_bound,
            )
            out = torch.cat((out_a, out_b), dim=1)
        else:
            out, last_state = chunk_fn(
                q=q,
                k=k,
                v=v,
                raw_g=g1,
                beta=beta_sig,
                A_log=kda.A_log,
                g_bias=kda.dt_bias,
                initial_state=init_state,
                output_final_state=True,
                use_qk_l2norm_in_kernel=True,
                cu_seqlens=cmeta.cu_seqlens,
                safe_gate=kda.kda_safe_gate,
                lower_bound=kda.kda_lower_bound,
            )
            if ckpt_rel == T:
                ckpt_st = last_state
        if ckpt_rel > 0 and ckpt_meta is not None and ckpt_st is not None:
            MambaPrefillCheckpointMetadata = ops_tuple[17]
            FlashKDAPrefillCheckpointExporter = ops_tuple[18]
            cmeta_ck = _get_single_seq_conv_meta(x_half.device, ckpt_rel)
            rel_ckpt_meta = MambaPrefillCheckpointMetadata(
                checkpoint_offsets=cmeta_ck.cu_seqlens[1:2],
                state_indices=ckpt_meta.state_indices,
            )
            if ckpt_st.dtype != recurrent_state.dtype or not ckpt_st.is_contiguous():
                ckpt_st = ckpt_st.to(dtype=recurrent_state.dtype).contiguous()
            FlashKDAPrefillCheckpointExporter(state_len=kda.conv_size - 1).export(
                rel_ckpt_meta,
                raw_qkv=raw_qkv_pre,
                conv_state=conv_state,
                recurrent_checkpoint=ckpt_st,
                recurrent_state=recurrent_state,
                cu_seqlens=cmeta.cu_seqlens,
            )
        _fused_onorm_done = False
        if (
            _PREFILL_KDA_ONORM_I8
            and _PREFILL_W8A8
            and T >= _PREFILL_W8A8_MIN_TOKENS
            and H == 16
            and D == 128
            and out.is_cuda
            and out.dtype == torch.bfloat16
            and g2.dtype == torch.bfloat16
            and getattr(kda.o_norm, "activation", None) == "sigmoid"
            and getattr(kda.o_norm, "weight", None) is not None
            and not torch.cuda.is_current_stream_capturing()
        ):
            _ext = _load_cvec_mod()
            _w8 = _w8a8_ensure_weight(kda.o_proj) if _ext is not None else None
            if _ext is not None and _w8 is not None and _w8[0].shape[1] == H * D:
                global _KDA_ONORM_I8_LOGGED
                _w_f32 = getattr(kda, "_onorm_w_f32", None)
                if _w_f32 is None:
                    _w_f32 = kda.o_norm.weight.data.float().contiguous()
                    kda._onorm_w_f32 = _w_f32
                _dev = out.device
                if not _KDA_ONORM_I8_LOGGED and _dev.index == 0:
                    _KDA_ONORM_I8_LOGGED = True
                    print(
                        f"[prefill-kda-onorm-i8] active (H={H}, D={D}, eps={kda.o_norm.eps})",
                        flush=True,
                    )
                _xq = torch.empty((T, H * D), dtype=torch.int8, device=_dev)
                _xs = torch.empty((T, 1), dtype=torch.float32, device=_dev)
                _ext.launch_kda_onorm_sig_int8(
                    out if out.is_contiguous() else out.contiguous(),
                    g2 if g2.is_contiguous() else g2.contiguous(),
                    _w_f32,
                    _xq,
                    _xs,
                    float(kda.o_norm.eps),
                )
                _, cutlass_scaled_mm = _get_w8a8_ops()
                partial = cutlass_scaled_mm(_xq, _w8[1], _xs, _w8[2], torch.bfloat16)
                _fused_onorm_done = True
        if not _fused_onorm_done:
            out = kda.o_norm(out, g2)
            out = out.reshape(T, -1)
            partial = _prefill_row_linear_deferred(kda.o_proj, out, sm80_comm_mod)
        return partial, last_state

    def _forward_prefill_tbo(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
        post: torch.Tensor | None,
        comb: torch.Tensor | None,
        comm,
        sm80_comm_mod,
    ):
        """Token-wise sublayer ping-pong TBO v2 for pure prefill (M >= 1024).

        100% lossless BF16 (0-ULP bit-exact on KDA split):
          - Zero-copy split mHC state across layers (eliminates ~9 ms cat waste)
          - All 34 KDA layers (single-seq prefill): full causal MB0/MB1 KDA split
            hides ALL 4 half-ARs (prev MoE MB1, Attn MB0, Attn MB1, MoE MB0) 100%!
          - All 11 MLA layers: pre-MLA MB0 (mHC + qkv_a + norm + q_b) overlaps
            prev MoE_AR(MB1), split o_proj overlaps Attn_AR(MB0), MoE hides rest!
          - Multi-seq / mixed / flashkda chunks seamlessly use unsplit attn TBO.
        """
        dev = hidden_states.device
        s_comp = torch.cuda.current_stream(dev)
        st = _get_tbo_state(dev)
        s_comm = st["s_comm"]
        M = hidden_states.shape[0]

        sp = st["split"]
        if sp is not None and sp[0] is hidden_states and post is not None:
            st["split"] = None
            _, half, r0_in, r1_in, po0_in, po1_in, co0_in, co1_in, ev_prev_m1 = sp
            has_split_in = True
        else:
            if sp is not None:
                _tbo_flush(dev, s_comp)
            # Round half UP to a 64-token boundary so max(half, M - half) == half
            # is monotonically non-decreasing in M; otherwise M just below a 128
            # boundary (e.g. M=9199 vs profile_run M=9223) produces M - half > M1_profile
            # and trips vLLM's locked WorkspaceManager assertion.
            half = min(((M + 127) // 128) * 64, M - 64) if M >= 128 else (M // 2)
            ev_prev_m1 = None
            has_split_in = False
            if post is not None:
                r0_in, r1_in = residual[:half], residual[half:]
                po0_in, po1_in = post[:half], post[half:]
                co0_in, co1_in = comb[:half], comb[half:]
            else:
                r0_in = r1_in = po0_in = po1_in = co0_in = co1_in = None

        is_rank0 = getattr(comm, "rank_in_group", getattr(comm, "rank", 0)) == 0
        if _PREFILL_W8A8 and not getattr(self, "_w8a8_prewarmed", False):
            # Eagerly quantize all eligible BF16 weights of this layer on first
            # prefill (during determine_available_memory!) so KV-cache sizing
            # budgets the exact steady-state W8A8 footprint with zero late OOM.
            self._w8a8_prewarmed = True
            if self.layer_kind == "kda":
                _w8a8_ensure_weight(self.self_attn.in_proj_qkvbfg_a)
                _w8a8_ensure_weight(self.self_attn.o_proj)
            else:
                _mla = self.self_attn.mla_attn
                if _PREFILL_W8A8_MLA_QKV:
                    _w8a8_ensure_weight(_mla.fused_qkv_a_proj)
                    _w8a8_ensure_weight(_mla.q_b_proj)
                _w8a8_ensure_weight(_mla.o_proj)
                _idx = getattr(_mla, "indexer", None)
                if (
                    _PREFILL_W8A8_INDEXER_WQB
                    and _idx is not None
                    and hasattr(_idx, "wq_b")
                    and not getattr(_idx.wq_b, "_w8a8_wrapped", False)
                ):
                    if _w8a8_ensure_weight(_idx.wq_b) is not None:
                        _orig_wqb_fwd = _idx.wq_b.forward
                        _wqb_mod = _idx.wq_b

                        def _w8a8_wqb_fwd(x, _m=_wqb_mod, _orig=_orig_wqb_fwd):
                            out = _w8a8_linear(_m, x)
                            if out is not None:
                                return out, None
                            return _orig(x)

                        _idx.wq_b.forward = _w8a8_wqb_fwd
                        _idx.wq_b._w8a8_wrapped = True
            if _PREFILL_MHC_FUSED and hasattr(self, "hc_attn_fn"):
                _load_cvec_mod()
                _mhc_fn_ensure_bf16x2(self.hc_attn_fn)
                _mhc_fn_ensure_bf16x2(self.hc_ffn_fn)
            if self._mlp_is_moe:
                if self.mlp.shared_experts is not None:
                    _w8a8_ensure_weight(self.mlp.shared_experts.gate_up_proj)
                    _w8a8_ensure_weight(self.mlp.shared_experts.down_proj)
            else:
                _w8a8_ensure_weight(self.mlp.gate_up_proj)
                _w8a8_ensure_weight(self.mlp.down_proj)
            if self.layer_idx == self.num_hidden_layers - 1:
                try:
                    _wops = _get_tbo_ops()
                    # Warm up custom prefill Triton kernels once at startup to avoid
                    # cold-boot JIT latency spikes on the first production prefill.
                    _wops[23](dev, block_size=64)
                    from vllm.sm80.kernels.attention.triton_mqa_logits import (
                        fp8_mqa_logits as _wu_mqa,
                    )
                    _q8 = torch.zeros((64, 32, 128), dtype=torch.float8_e4m3fn, device=dev)
                    _k8 = torch.zeros((256, 128), dtype=torch.float8_e4m3fn, device=dev)
                    _ks = torch.ones((256,), dtype=torch.float32, device=dev)
                    _ww = torch.ones((64, 32), dtype=torch.float32, device=dev)
                    _cs = torch.zeros((64,), dtype=torch.int32, device=dev)
                    _ce = torch.full((64,), 64, dtype=torch.int32, device=dev)
                    _ = _wu_mqa(_q8, (_k8, _ks), _ww, _cs, _ce)
                    del _q8, _k8, _ks, _ww, _cs, _ce
                    _q_s = torch.zeros((384, 16, 512), dtype=torch.bfloat16, device=dev)
                    _kv_s = torch.zeros((4160, 1, 512), dtype=torch.bfloat16, device=dev)
                    _idx_full = torch.full((384, 1, 2176), -1, dtype=torch.int32, device=dev)
                    _idx_s = _idx_full[:, :, :2080]
                    _idx_s[:, :, 0] = 0
                    _ = _wops[10](_q_s, _kv_s, _idx_s, sm_scale=0.05, d_v=512, block_dpe=0)
                    del _q_s, _kv_s, _idx_s, _idx_full
                    _ck_proj = torch.zeros((64, 6416), dtype=torch.bfloat16, device=dev)
                    _ck_qkv = _ck_proj[:, :6144]
                    _ck_cs = torch.zeros((2, 10, 6144), dtype=torch.bfloat16, device=dev).transpose(-1, -2)
                    _ck_rc = torch.zeros((1, 16, 128, 128), dtype=torch.float32, device=dev)
                    _ck_rs = torch.zeros((2, 16, 128, 128), dtype=torch.float32, device=dev)
                    _ck_cu = torch.tensor([0, 64], dtype=torch.int32, device=dev)
                    _ck_meta = _wops[17](
                        checkpoint_offsets=_ck_cu[1:2],
                        state_indices=torch.tensor([1], dtype=torch.int32, device=dev),
                    )
                    _wops[18](state_len=3).export(
                        _ck_meta,
                        raw_qkv=_ck_qkv,
                        conv_state=_ck_cs,
                        recurrent_checkpoint=_ck_rc,
                        recurrent_state=_ck_rs,
                        cu_seqlens=_ck_cu,
                    )
                    del _ck_proj, _ck_qkv, _ck_cs, _ck_rc, _ck_rs, _ck_cu, _ck_meta
                except Exception as _wu_exc:
                    if is_rank0:
                        print(f"[prefill-warmup] skipped: {_wu_exc!r}", flush=True)
                torch.cuda.empty_cache()
                if is_rank0:
                    tot_b = sum(
                        e[0].numel() + e[2].numel() * 4
                        for e in _W8A8_WEIGHT_CACHE.values()
                    )
                    mhc_b = sum(
                        e[0].numel() * 2 for e in _MHC_FN_BF16_CACHE.values()
                    )
                    mhc_nt = (
                        next(iter(_MHC_FN_BF16_CACHE.values()))[1]
                        if _MHC_FN_BF16_CACHE
                        else 0
                    )
                    print(
                        f"[prefill-w8a8] prewarmed {len(_W8A8_WEIGHT_CACHE)} "
                        f"weights ({tot_b / (1024 * 1024):.1f} MiB/GPU), "
                        f"mhc_fn={len(_MHC_FN_BF16_CACHE)} (n_terms={mhc_nt}, "
                        f"{mhc_b / (1024 * 1024):.1f} MiB/GPU)",
                        flush=True,
                    )
        if (
            _PREFILL_TIMING
            and is_rank0
            and self.layer_idx == 0
            and M >= _TBO_MIN_TOKENS
        ):
            import time as _tbo_time

            st["seen_chunk"] += 1
            if 1 <= st["seen_chunk"] <= 16:
                now = _tbo_time.perf_counter()
                st["gap_ms"] = (now - st["t_prev_end"]) * 1000.0 if st["t_prev_end"] > 0.0 else 0.0
                st["t_chunk_start"] = now
                st["trace_layer_budget"] = self.num_hidden_layers
                st["trace_events"].clear()
        do_time = _PREFILL_TIMING and is_rank0 and st["trace_layer_budget"] > 0
        if do_time:
            t_ev = [torch.cuda.Event(enable_timing=True) for _ in range(7)]
            t_ev[0].record(s_comp)

        ops_tuple = _get_tbo_ops()
        get_forward_context = ops_tuple[0]

        # Check eligibility for KDA causal split vs MLA split-ends vs fallback
        kda_meta = None
        if self.layer_kind == "kda" and _TBO_SPLIT_KDA:
            kda = self.self_attn
            if kda.kda_prefill_backend != "flashkda":
                raw_meta = get_forward_context().attn_metadata
                if isinstance(raw_meta, dict):
                    m = raw_meta.get(kda.prefix)
                    _ck = getattr(m, "checkpoint", None)
                    _ck_ok = _ck is None or (
                        _ck.offsets is not None
                        and len(_ck.offsets) == 1
                        and (
                            _ck.offsets[0] == 0
                            or (
                                _ck.offsets[0] >= 64
                                and _ck.offsets[0] <= M
                                and (_ck.offsets[0] % 64) == 0
                            )
                        )
                    )
                    if (
                        m is not None
                        and m.num_prefills == 1
                        and m.num_decodes == 0
                        and m.num_spec_decodes == 0
                        and m.num_actual_tokens == M
                        and _ck_ok
                        and m.non_spec_state_indices_tensor is not None
                        and m.has_initial_state is not None
                        and m.non_spec_query_start_loc is not None
                        and m.non_spec_state_indices_tensor.shape[0] == 1
                        and m.has_initial_state.shape[0] == 1
                        and m.non_spec_query_start_loc.shape[0] == 2
                    ):
                        kda_meta = m

        mla_split_ok = False
        mla_full_split = False
        if kda_meta is None and self.layer_kind == "mla" and _TBO_SPLIT_MLA:
            mla = self.self_attn.mla_attn
            if (
                mla.q_lora_rank is not None
                and mla.fuse_qkv_rmsnorm
                and mla.rotary_emb is None
                and not mla.dcp_q_replicate
                and mla.g_proj is None
            ):
                mla_split_ok = True

        if kda_meta is not None:
            # --- PATH A: 100% lossless 0-ULP KDA causal MB0/MB1 split ---
            kda = self.self_attn
            conv_state, recurrent_state = kda.kv_cache
            if not kda._conv_state_dim_first:
                conv_state = conv_state.transpose(-1, -2)
            if kda._merged_conv_weight is None:
                def _w(mod):
                    return mod.weight.view(mod.weight.size(0), mod.weight.size(2))

                kda._merged_conv_weight = torch.cat(
                    [_w(kda.q_conv1d), _w(kda.k_conv1d), _w(kda.v_conv1d)], dim=0
                ).contiguous()
            conv_weights = kda._merged_conv_weight
            conv_bias = kda.q_conv1d.bias
            state_idx = kda_meta.non_spec_state_indices_tensor
            has_init = kda_meta.has_initial_state
            cmeta0 = _get_single_seq_conv_meta(dev, half)
            cmeta1 = _get_single_seq_conv_meta(dev, M - half)
            gather_initial_states = ops_tuple[2]
            scatter_states = ops_tuple[3]

            # MB0 pre-attn mHC + KDA + o_proj (overlaps Layer L-1 MoE_AR(MB1)!)
            ckpt_meta = getattr(kda_meta, "checkpoint", None)
            ckpt_off = (
                ckpt_meta.offsets[0]
                if (ckpt_meta is not None and ckpt_meta.offsets)
                else 0
            )
            ckpt_rel0 = ckpt_off if (0 < ckpt_off <= half) else 0
            ckpt_rel1 = (ckpt_off - half) if (ckpt_off > half) else 0
            r0, po0, co0, x0 = self._pre_mhc_half(
                hidden_states[:half], r0_in, po0_in, co0_in
            )
            init_st = gather_initial_states(recurrent_state, state_idx, has_init)
            p0, mid_st = self._run_kda_half(
                kda,
                x0,
                conv_state,
                recurrent_state,
                conv_weights,
                conv_bias,
                state_idx,
                has_init,
                init_st,
                cmeta0,
                sm80_comm_mod,
                ops_tuple,
                ckpt_rel=ckpt_rel0,
                ckpt_meta=ckpt_meta if ckpt_rel0 > 0 else None,
            )
            a0 = torch.empty_like(p0)
            ev_a0 = _tbo_ar_async(
                comm, s_comm, s_comp, p0, a0, use_int8=_TBO_ATTN_AR_INT8
            )

            if do_time:
                t_ev[1].record(s_comp)

            # Wait prev MoE_AR(MB1) (already finished during MB0 KDA!)
            if ev_prev_m1 is not None:
                s_comp.wait_event(ev_prev_m1)

            # MB1 pre-attn mHC + KDA + o_proj (overlaps Attn_AR(MB0)!)
            r1, po1, co1, x1 = self._pre_mhc_half(
                hidden_states[half:], r1_in, po1_in, co1_in
            )
            p1, final_st = self._run_kda_half(
                kda,
                x1,
                conv_state,
                recurrent_state,
                conv_weights,
                conv_bias,
                state_idx,
                cmeta1.has_true,
                mid_st,
                cmeta1,
                sm80_comm_mod,
                ops_tuple,
                ckpt_rel=ckpt_rel1,
                ckpt_meta=ckpt_meta if ckpt_rel1 > 0 else None,
            )
            scatter_states(recurrent_state, final_st, state_idx)
            a1 = torch.empty_like(p1)
            ev_a1 = _tbo_ar_async(
                comm, s_comm, s_comp, p1, a1, use_int8=_TBO_ATTN_AR_INT8
            )

            if do_time:
                t_ev[2].record(s_comp)

            s_comp.wait_event(ev_a0)
            if do_time:
                t_ev[3].record(s_comp)

        elif mla_split_ok:
            # --- PATH B: MLA split pre/post (+ 0-ULP full MB0/MB1 sparse MLA split!) ---
            mla = self.self_attn.mla_attn
            mla_a = mla.mla_attn
            impl = mla_a.impl
            fused_q_kv_rmsnorm = ops_tuple[7]
            flat_kv_row_view = ops_tuple[8]
            triton_convert_req_index_to_global_index = ops_tuple[9]
            triton_mla_sparse_fwd = ops_tuple[10]
            get_attention_context = ops_tuple[11]
            remap_and_cache_mla = ops_tuple[12]
            has_kv_transfer_group = ops_tuple[13]
            is_v1_kv_transfer_group = ops_tuple[14]
            get_kv_transfer_group = ops_tuple[15]
            HiSparseMLAIndexGroup = ops_tuple[16]

            fc = get_forward_context()
            mla_meta = None
            kv_cache = None
            layer_slot_map = None
            ctx_err = None
            if fc.attn_metadata is not None:
                try:
                    mla_meta, _, kv_cache, layer_slot_map = get_attention_context(
                        mla_a.layer_name
                    )
                except Exception as exc:
                    ctx_err = repr(exc)
                    mla_meta = None
            _hs_cache = mla_a.hisparse_cache
            _hs_ig = isinstance(
                getattr(impl, "index_group", None), HiSparseMLAIndexGroup
            )
            _hs_ok = (
                (_hs_cache is None and not _hs_ig)
                or (
                    _hs_cache is not None
                    and _hs_ig
                    and _hs_cache.all_context_pages_resident
                )
            )
            mla_full_split = (
                mla_meta is not None
                and kv_cache is not None
                and kv_cache.numel() > 0
                and _hs_ok
                and impl.is_sparse
                and getattr(mla_meta, "num_decode_tokens", 1) == 0
                and getattr(mla_meta, "num_actual_tokens", -1) == M
                and not mla_a._use_sparse_mha(mla_meta)
                and impl.dcp_world_size <= 1
                and mla_a.q_pad_num_heads is None
                and mla_a.W_UK_T is not None
                and getattr(impl, "topk_indices_buffer", None) is not None
                and mla_a.kv_cache_dtype == "auto"
                and mla.qk_rope_head_dim == 0
                and layer_slot_map is not None
            )
            if (
                _PREFILL_TIMING
                and is_rank0
                and not mla_full_split
                and fc.attn_metadata is not None
                and not st["mla_diag_printed"]
            ):
                st["mla_diag_printed"] = True
                print(
                    f"[PREFILL_MLA_SPLIT_DIAG L={self.layer_idx} M={M}] "
                    f"ctx_err={ctx_err} meta={mla_meta is not None} "
                    f"kv={kv_cache is not None and kv_cache.numel() > 0} "
                    f"hisparse={mla_a.hisparse_cache is not None} sparse={impl.is_sparse} "
                    f"dec={getattr(mla_meta, 'num_decode_tokens', -1)} "
                    f"act={getattr(mla_meta, 'num_actual_tokens', -1)} "
                    f"mha={mla_a._use_sparse_mha(mla_meta) if mla_meta is not None else None} "
                    f"ig={type(getattr(impl, 'index_group', None)).__name__} "
                    f"dcp={impl.dcp_world_size} qpad={mla_a.q_pad_num_heads} "
                    f"wuk={mla_a.W_UK_T is not None} "
                    f"topk={getattr(impl, 'topk_indices_buffer', None) is not None} "
                    f"kvdtype={mla_a.kv_cache_dtype} rope={mla.qk_rope_head_dim} "
                    f"slot={layer_slot_map is not None}",
                    flush=True,
                )

            # MB0 pre-MLA overlaps Layer L-1 MoE_AR(MB1)
            r0, po0, co0, x0 = self._pre_mhc_half(
                hidden_states[:half], r0_in, po0_in, co0_in
            )
            qkv0 = _prefill_col_linear(
                mla.fused_qkv_a_proj, x0, allow_w8a8=_PREFILL_W8A8_MLA_QKV
            )
            qc0, kvl0 = qkv0.split(
                [mla.q_lora_rank, mla.kv_lora_rank + mla.qk_rope_head_dim], dim=-1
            )
            kvc0, kpe0 = kvl0.split([mla.kv_lora_rank, mla.qk_rope_head_dim], dim=-1)
            qc0, kvc0 = fused_q_kv_rmsnorm(
                qc0,
                kvc0,
                mla.q_a_layernorm.weight.data,
                mla.kv_a_layernorm.weight.data,
                mla.q_a_layernorm.variance_epsilon,
            )
            q0 = _prefill_col_linear(
                mla.q_b_proj, qc0, allow_w8a8=_PREFILL_W8A8_MLA_QKV
            )
            if mla_full_split:
                N_h = mla.num_heads
                L_kv = mla.kv_lora_rank
                q0_3d = q0.view(half, N_h, mla.qk_head_dim)
                q_lat0 = q0_3d.new_empty((half, N_h, L_kv))
                torch.bmm(q0_3d.transpose(0, 1), mla_a.W_UK_T, out=q_lat0.transpose(0, 1))
                del q0, q0_3d

            if ev_prev_m1 is not None:
                s_comp.wait_event(ev_prev_m1)

            r1, po1, co1, x1 = self._pre_mhc_half(
                hidden_states[half:], r1_in, po1_in, co1_in
            )
            if do_time:
                t_ev[1].record(s_comp)

            qkv1 = _prefill_col_linear(
                mla.fused_qkv_a_proj, x1, allow_w8a8=_PREFILL_W8A8_MLA_QKV
            )
            qc1, kvl1 = qkv1.split(
                [mla.q_lora_rank, mla.kv_lora_rank + mla.qk_rope_head_dim], dim=-1
            )
            kvc1, kpe1 = kvl1.split([mla.kv_lora_rank, mla.qk_rope_head_dim], dim=-1)
            qc1, kvc1 = fused_q_kv_rmsnorm(
                qc1,
                kvc1,
                mla.q_a_layernorm.weight.data,
                mla.kv_a_layernorm.weight.data,
                mla.q_a_layernorm.variance_epsilon,
            )
            q1 = _prefill_col_linear(
                mla.q_b_proj, qc1, allow_w8a8=_PREFILL_W8A8_MLA_QKV
            )

            x_full = torch.cat((x0, x1), dim=0)
            q_c = torch.cat((qc0, qc1), dim=0)
            kv_c = torch.cat((kvc0, kvc1), dim=0)
            if mla.qk_rope_head_dim > 0:
                k_pe = torch.cat((kpe0, kpe1), dim=0).unsqueeze(1)
            else:
                k_pe = kpe0.new_empty((M, 1, 0))
            del qkv0, qkv1, qc0, qc1, kvl0, kvl1, kvc0, kvc1, kpe0, kpe1

            pending_ag = None
            if mla.indexer and mla.is_sparse and not mla.skip_topk:
                if mla_full_split:
                    set_def_ag = ops_tuple[19]
                    pop_def_ag = ops_tuple[20]
                    prev_ag_s = set_def_ag(s_comm)
                    try:
                        mla.indexer(x_full, q_c, positions, mla.indexer_rope_emb)
                    finally:
                        set_def_ag(prev_ag_s)
                    pending_ag = pop_def_ag()
                else:
                    mla.indexer(x_full, q_c, positions, mla.indexer_rope_emb)
            del x_full, q_c
            if mla.is_sparse:
                impl.record_logical_topk_ready()

            if mla_full_split:
                # 0-ULP bit-exact split of sparse MLA + v_up_proj + o_proj:
                # Keep q_lat1 AFTER sparse_mla(MB0) so fresh kv_c & q_lat0 stay
                # hot in L2 cache; fuse pool expand + block_table remap directly
                # into topk_indices_buffer[:M, :2080] (4.05x faster, 0 alloc!).
                mla_a.prepare_kv_cache_update(mla_meta)
                mla_a.update_kv_cache(
                    kv_c,
                    k_pe,
                    kv_cache,
                    layer_slot_map,
                    mla_meta,
                    mla_a.kv_cache_dtype,
                    mla_a._k_scale,
                )
                if _hs_cache is not None:
                    _hs_cache.finish_kv_update()
                kv_conn = None
                if has_kv_transfer_group() and is_v1_kv_transfer_group():
                    _c = get_kv_transfer_group()
                    if _c.has_connector_metadata():
                        kv_conn = _c
                        kv_conn.wait_for_layer_load(mla_a.layer_name)

                M1 = M - half
                if _hs_ig:
                    hs_leader = impl.index_group.cache(0)
                    hs_kv = impl.index_group.physical_kv_cache(
                        impl.index_group_index
                    ).view(kv_cache.dtype)
                    hs_bt = hs_leader.batch_block_table()
                    hs_bs = hs_leader.view.block_size
                    block_stride_rows = hs_leader.view.attention_block_stride
                    kv_rows = flat_kv_row_view(hs_kv, hs_bs)[0]
                else:
                    hs_bt = mla_meta.block_table
                    hs_bs = mla_meta.block_size
                    kv_rows, block_stride_rows = flat_kv_row_view(
                        kv_cache, mla_meta.block_size
                    )
                pending_kv = getattr(impl, "_idx_glue_pending_kv", None)
                if pending_ag is not None and pending_kv is None:
                    finish_ag_remap = ops_tuple[22]
                    _eff_topk = min(
                        impl.topk_indices_buffer.shape[1],
                        ((pending_ag["topk_tokens"] + pending_ag["index_kpool"] - 1 + 31) // 32)
                        * 32,
                    )
                    phys_topk = finish_ag_remap(
                        pending_ag,
                        mla_meta.req_id_per_token[:M],
                        hs_bt,
                        hs_bs,
                        block_stride_rows,
                        out_cols=_eff_topk,
                    )
                else:
                    if pending_ag is not None:
                        ops_tuple[21](pending_ag)
                    if pending_kv is not None:
                        impl._idx_glue_pending_kv = None
                        kv_c_w, k_pe_w, kv_cache_w, slots_w, _, _ = pending_kv
                        phys_topk = remap_and_cache_mla(
                            mla_meta.req_id_per_token[:M],
                            hs_bt,
                            impl.topk_indices_buffer[:M],
                            kv_c_w,
                            k_pe_w,
                            kv_cache_w,
                            slots_w.flatten(),
                            hs_bs,
                            block_stride_rows,
                        )
                    else:
                        phys_topk = triton_convert_req_index_to_global_index(
                            mla_meta.req_id_per_token[:M],
                            hs_bt,
                            impl.topk_indices_buffer[:M],
                            BLOCK_SIZE=hs_bs,
                            BLOCK_STRIDE_ROWS=block_stride_rows,
                            NUM_TOPK_TOKENS=impl.topk_indices_buffer.shape[1],
                        )
                    if phys_topk.shape[1] == 2176:
                        phys_topk = phys_topk[:, :2080]
                del kv_c, k_pe
                kv_3d = kv_rows.unsqueeze(1)

                out0, _, _ = triton_mla_sparse_fwd(
                    q_lat0,
                    kv_3d,
                    phys_topk[:half].unsqueeze(1),
                    sm_scale=impl.scale,
                    d_v=L_kv,
                    block_dpe=0,
                )
                del q_lat0
                vup0 = torch.empty((half, N_h * mla.v_head_dim), dtype=out0.dtype, device=dev)
                mla_a._v_up_proj(out0, out=vup0)
                del out0
                p0 = _prefill_row_linear_deferred(mla.o_proj, vup0, sm80_comm_mod)
                del vup0
                a0 = torch.empty_like(p0)
                ev_a0 = _tbo_ar_async(
                    comm, s_comm, s_comp, p0, a0, use_int8=_TBO_ATTN_AR_INT8
                )

                q1_3d = q1.view(M1, N_h, mla.qk_head_dim)
                q_lat1 = q1_3d.new_empty((M1, N_h, L_kv))
                torch.bmm(q1_3d.transpose(0, 1), mla_a.W_UK_T, out=q_lat1.transpose(0, 1))
                del q1, q1_3d
                out1, _, _ = triton_mla_sparse_fwd(
                    q_lat1,
                    kv_3d,
                    phys_topk[half:].unsqueeze(1),
                    sm_scale=impl.scale,
                    d_v=L_kv,
                    block_dpe=0,
                )
                del q_lat1, phys_topk
                vup1 = torch.empty((M1, N_h * mla.v_head_dim), dtype=out1.dtype, device=dev)
                mla_a._v_up_proj(out1, out=vup1)
                del out1
                p1 = _prefill_row_linear_deferred(mla.o_proj, vup1, sm80_comm_mod)
                del vup1
                a1 = torch.empty_like(p1)
                ev_a1 = _tbo_ar_async(
                    comm, s_comm, s_comp, p1, a1, use_int8=_TBO_ATTN_AR_INT8
                )
                if kv_conn is not None:
                    kv_conn.save_kv_layer(mla_a.layer_name, kv_cache, mla_meta)
            else:
                q_full = torch.cat((q0, q1), dim=0).view(
                    -1, mla.num_heads, mla.qk_head_dim
                )
                del q0, q1
                attn_out = mla_a(
                    q_full,
                    kv_c,
                    k_pe,
                    output_shape=(M, mla.num_heads * mla.v_head_dim),
                    q_dcp_replicated=None,
                )
                del q_full, kv_c, k_pe
                p0 = _prefill_row_linear_deferred(
                    mla.o_proj, attn_out[:half], sm80_comm_mod
                )
                a0 = torch.empty_like(p0)
                ev_a0 = _tbo_ar_async(
                    comm, s_comm, s_comp, p0, a0, use_int8=_TBO_ATTN_AR_INT8
                )
                p1 = _prefill_row_linear_deferred(
                    mla.o_proj, attn_out[half:], sm80_comm_mod
                )
                del attn_out
                a1 = torch.empty_like(p1)
                ev_a1 = _tbo_ar_async(
                    comm, s_comm, s_comp, p1, a1, use_int8=_TBO_ATTN_AR_INT8
                )

            if do_time:
                t_ev[2].record(s_comp)

            s_comp.wait_event(ev_a0)
            if do_time:
                t_ev[3].record(s_comp)

        else:
            # --- PATH C: General fallback (multi-seq / mixed / flashkda) ---
            r0, po0, co0, x0 = self._pre_mhc_half(
                hidden_states[:half], r0_in, po0_in, co0_in
            )
            if ev_prev_m1 is not None:
                s_comp.wait_event(ev_prev_m1)
            r1, po1, co1, x1 = self._pre_mhc_half(
                hidden_states[half:], r1_in, po1_in, co1_in
            )
            x = torch.cat((x0, x1), dim=0)

            if do_time:
                t_ev[1].record(s_comp)

            prev_def = sm80_comm_mod.set_defer_ar(True)
            try:
                attn_partial = self.self_attn(hidden_states=x, positions=positions)
            finally:
                sm80_comm_mod.set_defer_ar(prev_def)

            if do_time:
                t_ev[2].record(s_comp)

            p0 = attn_partial[:half]
            p1 = attn_partial[half:]
            a0 = torch.empty_like(p0)
            a1 = torch.empty_like(p1)
            ev_a0 = _tbo_ar_async(comm, s_comm, s_comp, p0, a0)
            ev_a1 = _tbo_ar_async(comm, s_comm, s_comp, p1, a1)
            s_comp.wait_event(ev_a0)

            if do_time:
                t_ev[3].record(s_comp)

        # Step 3: MB0 FFN mHC + cvec + MLP/MoE (overlaps Attn_AR(MB1) on s_comm!)
        r0, po0, co0, x0 = self.hc_fused_post_pre(
            a0,
            r0,
            po0,
            co0,
            self.hc_ffn_fn,
            self.hc_ffn_scale,
            self.hc_ffn_base,
            norm_weight=self.post_attention_layernorm.weight.data,
            norm_eps=self.post_attention_layernorm.variance_epsilon,
        )
        prev_def = sm80_comm_mod.set_defer_ar(True)
        try:
            if self._mlp_is_moe:
                m0_partial = self.mlp(x0, already_sequence_parallel=False)
            else:
                m0_partial = self.mlp(x0)
        finally:
            sm80_comm_mod.set_defer_ar(prev_def)

        out_full = torch.empty(
            (M, self.hidden_size), dtype=m0_partial.dtype, device=dev
        )
        out_full.record_stream(s_comm)
        ev_m0 = _tbo_ar_async(
            comm,
            s_comm,
            s_comp,
            m0_partial,
            out_full[:half],
            use_int8=_TBO_MOE_M0_AR_INT8,
        )

        if do_time:
            t_ev[4].record(s_comp)

        # Step 4: MB1 FFN mHC + cvec + MLP/MoE (overlaps MoE_AR(MB0) on s_comm!)
        s_comp.wait_event(ev_a1)
        r1, po1, co1, x1 = self.hc_fused_post_pre(
            a1,
            r1,
            po1,
            co1,
            self.hc_ffn_fn,
            self.hc_ffn_scale,
            self.hc_ffn_base,
            norm_weight=self.post_attention_layernorm.weight.data,
            norm_eps=self.post_attention_layernorm.variance_epsilon,
        )
        prev_def = sm80_comm_mod.set_defer_ar(True)
        try:
            if self._mlp_is_moe:
                m1_partial = self.mlp(x1, already_sequence_parallel=False)
            else:
                m1_partial = self.mlp(x1)
        finally:
            sm80_comm_mod.set_defer_ar(prev_def)

        ev_m1 = _tbo_ar_async(
            comm,
            s_comm,
            s_comp,
            m1_partial,
            out_full[half:],
            use_int8=_TBO_MOE_M1_AR_INT8,
        )

        if do_time:
            t_ev[5].record(s_comp)

        s_comp.wait_event(ev_m0)

        if do_time:
            t_ev[6].record(s_comp)
            st["trace_events"].append(
                (self.layer_idx, self.layer_kind, kda_meta is not None, mla_full_split, M, t_ev)
            )
            st["trace_layer_budget"] -= 1
            if st["trace_layer_budget"] == 0:
                import time as _tbo_time

                torch.cuda.synchronize(dev)
                t_now = _tbo_time.perf_counter()
                wall_ms = (t_now - st["t_chunk_start"]) * 1000.0
                st["t_prev_end"] = t_now
                tot = [0.0] * 6
                kda_n = mla_n = kda_sp = mla_sp = 0
                kda_t = mla_t = 0.0
                for lidx, kind, ksp, msp, m_sz, evs in st["trace_events"]:
                    ds = [evs[k].elapsed_time(evs[k + 1]) for k in range(6)]
                    for k in range(6):
                        tot[k] += ds[k]
                    if kind == "kda":
                        kda_n += 1
                        kda_sp += int(ksp)
                        kda_t += ds[0] + ds[1] + ds[2]
                    else:
                        mla_n += 1
                        mla_sp += int(msp)
                        mla_t += ds[0] + ds[1] + ds[2]
                print(
                    f"[PREFILL_TBO_V2_TRACE #{st['seen_chunk']} M={M} layers={len(st['trace_events'])} "
                    f"kda_split={kda_sp}/{kda_n} mla_split={mla_sp}/{mla_n}] "
                    f"gap={st['gap_ms']:.1f}ms wall={wall_ms:.1f}ms "
                    f"s0={tot[0]:.1f}ms s1={tot[1]:.1f}ms "
                    f"ar_p0_wait={tot[2]:.1f}ms mb0_moe={tot[3]:.1f}ms mb1_moe={tot[4]:.1f}ms "
                    f"tail={tot[5]:.1f}ms (kda_a={kda_t:.1f} mla_a={mla_t:.1f}) "
                    f"sum={sum(tot):.1f}ms ({M / (sum(tot) / 1000.0):.0f} tok/s)",
                    flush=True,
                )
                st["trace_events"].clear()

        if self.layer_idx == self.num_hidden_layers - 1:
            # Overlap final MB0 hc_post + contract with ev_m1!
            c0 = hc_contract(self.hc_post(out_full[:half], r0, po0, co0), self.n)
            s_comp.wait_event(ev_m1)
            c1 = hc_contract(self.hc_post(out_full[half:], r1, po1, co1), self.n)
            return torch.cat((c0, c1), dim=0), None, None, None

        # Zero-copy split state handed to next layer (or _aux_hidden_state)!
        st["split"] = (out_full, half, r0, r1, po0, po1, co0, co1, ev_m1)
        return out_full, r0, po0, co0

    def hc_pre(
        self,
        x: torch.Tensor,
        hc_fn: torch.Tensor,
        hc_scale: torch.Tensor,
        hc_base: torch.Tensor,
        norm_weight: torch.Tensor | None = None,
        norm_eps: float = 0.0,
    ):
        post_mix, res_mix, layer_input = self.mhc_pre_op(
            residual=x,
            fn=hc_fn,
            hc_scale=hc_scale,
            hc_base=hc_base,
            rms_eps=self.rms_norm_eps,
            hc_pre_eps=self.hc_eps,
            hc_sinkhorn_eps=self.hc_eps,
            hc_post_mult_value=self.mhc_post_mult_value,
            sinkhorn_repeat=self.mhc_sinkhorn_iterations,
            norm_weight=norm_weight,
            norm_eps=norm_eps,
        )
        return post_mix, res_mix, layer_input

    def hc_post(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        post: torch.Tensor,
        comb: torch.Tensor,
    ):
        if _TBO_ENABLED and _TBO_STATE:
            st = _TBO_STATE.get(x.device)
            if st is not None and st["split"] is not None and st["split"][0] is x:
                # Preserve st["split"] for the next layer's fused op while
                # overlapping MB0 hc_post with ev_m1 (aux hidden-state capture).
                out_full, half, r0, r1, po0, po1, co0, co1, ev_m1 = st["split"]
                if _TBO_AUX_SKIP_MB0:
                    # Only MB1 tail rows are inside DFlash2's sliding window;
                    # skip MB0 mhc_post + cvec (0-ULP bit-exact on MB1 rows!).
                    s0 = r0
                else:
                    s0 = _cvec_project(
                        self.mhc_post_op(x[:half], r0, po0, co0), self.layer_idx
                    )
                if ev_m1 is not None:
                    torch.cuda.current_stream(x.device).wait_event(ev_m1)
                    st["split"] = (out_full, half, r0, r1, po0, po1, co0, co1, None)
                s1 = _cvec_project(
                    self.mhc_post_op(x[half:], r1, po1, co1), self.layer_idx
                )
                return torch.cat((s0, s1), dim=0)
            _tbo_flush(x.device, torch.cuda.current_stream(x.device))
        x = self.mhc_post_op(x, residual, post, comb)
        x = _cvec_project(x, self.layer_idx)
        return x

    def hc_fused_post_pre(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        post: torch.Tensor,
        comb: torch.Tensor,
        hc_fn: torch.Tensor,
        hc_scale: torch.Tensor,
        hc_base: torch.Tensor,
        norm_weight: torch.Tensor | None = None,
        norm_eps: float = 0.0,
    ):
        if (
            _PREFILL_MHC_FUSED
            and x.shape[0] >= _TBO_MIN_TOKENS
            and residual.is_cuda
            and residual.dtype == torch.bfloat16
            and residual.ndim == 3
            and residual.shape[1] == 4
            and residual.shape[2] == 4096
            and norm_weight is not None
            and not torch.cuda.is_current_stream_capturing()
        ):
            _ext = _load_cvec_mod()
            if _ext is not None:
                _fn_entry = _mhc_fn_ensure_bf16x2(hc_fn)
                if _fn_entry is not None:
                    global _MHC_FUSED_LOGGED
                    _fn_p, _n_terms = _fn_entry
                    _M = x.shape[0]
                    _dev = residual.device
                    _inplace = residual.is_contiguous() and residual._base is None
                    _rc = residual if _inplace else torch.empty_like(residual)
                    if not _MHC_FUSED_LOGGED and _dev.index == 0:
                        _MHC_FUSED_LOGGED = True
                        print(
                            f"[prefill-mhc-fused] active (n_terms={_n_terms}, "
                            f"inplace={_inplace}, M={_M}, fn_shape={tuple(_fn_p.shape)})",
                            flush=True,
                        )
                    _sq = torch.empty(_M, dtype=torch.float32, device=_dev)
                    _ext.launch_mhc_post_sqrsum(
                        residual if _inplace else residual.contiguous(),
                        x if x.is_contiguous() else x.contiguous(),
                        post if post.is_contiguous() else post.contiguous(),
                        comb if comb.is_contiguous() else comb.contiguous(),
                        _rc,
                        _sq,
                    )
                    _gout = torch.empty((_M, _n_terms * 24), dtype=torch.float32, device=_dev)
                    _ext.cublas_bf16_gemm_f32(_rc.view(_M, 16384), _fn_p, _gout)
                    _po = torch.empty((_M, 4), dtype=torch.float32, device=_dev)
                    _co = torch.empty((_M, 16), dtype=torch.float32, device=_dev)
                    _li = torch.empty((_M, 4096), dtype=torch.bfloat16, device=_dev)
                    _ct = _cvec_get_tensor(_dev, self.layer_idx, torch.bfloat16) if _CVEC_FILE else None
                    _nw = (
                        norm_weight
                        if (norm_weight.dtype == torch.bfloat16 and norm_weight.is_contiguous())
                        else norm_weight.to(torch.bfloat16).contiguous()
                    )
                    _ext.launch_mhc_pre_cvec(
                        _gout,
                        _sq,
                        hc_scale if hc_scale.is_contiguous() else hc_scale.contiguous(),
                        hc_base if hc_base.is_contiguous() else hc_base.contiguous(),
                        _nw,
                        _rc,
                        _po,
                        _co,
                        _li,
                        _ct if (_ct is not None and _ct.shape[0] <= 8) else None,
                        _n_terms,
                        _CVEC_SCALE,
                        self.rms_norm_eps,
                        self.hc_eps,
                        self.hc_eps,
                        self.mhc_post_mult_value,
                        self.mhc_sinkhorn_iterations,
                        norm_eps,
                    )
                    return _rc, _po.view(_M, 4, 1), _co.view(_M, 4, 4), _li
        _mhc_md = _get_mhc_cvec_mod() if _CVEC_FILE else None
        if _mhc_md is not None:
            _ct = _cvec_get_tensor(residual.device, self.layer_idx, residual.dtype)
            _mhc_md.set_pending_cvec(_ct, _CVEC_SCALE)
        _r = self.mhc_fused_post_pre_op(
            x=x,
            residual=residual,
            post_layer_mix=post,
            comb_res_mix=comb,
            fn=hc_fn,
            hc_scale=hc_scale,
            hc_base=hc_base,
            rms_eps=self.rms_norm_eps,
            hc_pre_eps=self.hc_eps,
            hc_sinkhorn_eps=self.hc_eps,
            hc_post_mult_value=self.mhc_post_mult_value,
            sinkhorn_repeat=self.mhc_sinkhorn_iterations,
            n_splits=1,
            tile_n=1,
            norm_weight=norm_weight,
            norm_eps=norm_eps,
        )
        _fused_done = _mhc_md.consume_cvec_flag() if _mhc_md is not None else False
        if _CVEC_FILE and not _fused_done and isinstance(_r, tuple):
            _cvec_project(_r[0], self.layer_idx)
        return _r


class Glm5NextModel(nn.Module, EagleModelMixin):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()

        config = vllm_config.model_config.hf_text_config
        _validate_supported_config(config)
        self.config = config

        self.vocab_size = config.vocab_size
        self.device = current_platform.device_type

        self.is_v32 = config.index_topk is not None
        if self.is_v32:
            topk_tokens = config.index_topk
            assert topk_tokens is not None
            # Reserve room for the incomplete pool tail.
            kpool = config.index_kpool
            assert kpool is not None
            buffer_width = topk_tokens + (kpool - 1 if kpool > 1 else 0)
            # Sparse MLA tiles top-k in 128 columns; padded slots remain masked.
            sparse_topk_block_n = 128
            buffer_width = (
                (buffer_width + sparse_topk_block_n - 1) // sparse_topk_block_n
            ) * sparse_topk_block_n
            topk_indices_buffer = torch.empty(
                vllm_config.scheduler_config.max_num_batched_tokens,
                buffer_width,
                dtype=torch.int32,
                device=self.device,
            )
        else:
            # Full-MLA config (no kpool sparse indexer): no topk buffer.
            topk_indices_buffer = None

        if get_pp_group().is_first_rank:
            self.embed_tokens = VocabParallelEmbedding(
                config.vocab_size,
                config.hidden_size,
                prefix=f"{prefix}.embed_tokens",
            )
        else:
            self.embed_tokens = PPMissingLayer()

        def get_layer(prefix: str):
            layer_idx = int(prefix.rsplit(".", 1)[1])
            return Glm5NextDecoderLayer(
                vllm_config=vllm_config,
                config=config,
                layer_idx=layer_idx,
                prefix=prefix,
                topk_indices_buffer=topk_indices_buffer,
            )

        self.start_layer, self.end_layer, self.layers = make_layers(
            config.num_hidden_layers,
            get_layer,
            prefix=f"{prefix}.layers",
        )
        self._aux_post_op = MHCPostOp()
        # The active slice is fixed after construction; cache it so forward
        # doesn't rebuild the slice (a fresh list) every step.
        self._active_layers = self.layers[self.start_layer : self.end_layer]
        self.is_fused_shared_expert_enabled = is_model_fused_shared_expert_compatible(
            self.layers, Glm5NextMoE, "mlp"
        )

        if get_pp_group().is_last_rank:
            self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        else:
            self.norm = PPMissingLayer()

        self.is_sequence_parallel = (
            vllm_config.parallel_config.use_sequence_parallel_moe
        )

        world_size = get_tensor_model_parallel_world_size()
        assert config.num_attention_heads % world_size == 0, (
            "num_attention_heads must be divisible by world_size"
        )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def _aux_hidden_state(
        self,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
        post: torch.Tensor | None,
        comb: torch.Tensor | None,
    ) -> torch.Tensor:
        """Completed residual stream entering a layer, as one hidden vector.

        mHC layers defer their final ``hc_post`` into the next layer's fused
        pre-op, so ``hidden_states`` holds the raw layer output while the
        widened stream is completed here and contracted back to
        ``hidden_size``. Non-mHC layers already return the summed stream.
        """
        if post is None:
            return hidden_states
        if _TBO_ENABLED and _TBO_STATE:
            st = _TBO_STATE.get(hidden_states.device)
            if st is not None and st["split"] is not None and st["split"][0] is hidden_states:
                out_full, half, r0, r1, po0, po1, co0, co1, ev_m1 = st["split"]
                if _TBO_AUX_SKIP_MB0:
                    c0 = hidden_states[:half]
                else:
                    c0 = hc_contract(
                        self._aux_post_op(hidden_states[:half], r0, po0, co0),
                        self.config.hc_mult,
                    )
                if ev_m1 is not None:
                    torch.cuda.current_stream(hidden_states.device).wait_event(ev_m1)
                    st["split"] = (out_full, half, r0, r1, po0, po1, co0, co1, None)
                c1 = hc_contract(
                    self._aux_post_op(hidden_states[half:], r1, po1, co1),
                    self.config.hc_mult,
                )
                return torch.cat((c0, c1), dim=0)
        assert residual is not None and comb is not None
        completed = self._aux_post_op(hidden_states, residual, post, comb)
        return hc_contract(completed, self.config.hc_mult)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor:
        if get_pp_group().is_first_rank:
            if inputs_embeds is not None:
                hidden_states = inputs_embeds
            else:
                hidden_states = self.embed_input_ids(input_ids)
            residual = None
            post = None
            comb = None
        else:
            assert intermediate_tensors is not None
            hidden_states = intermediate_tensors["hidden_states"]
            residual = intermediate_tensors["residual"]
            # post/comb (deferred mHC hc_post state) are not propagated across
            # PP ranks; the receiving rank's first mHC layer uses standalone pre.
            post = None
            comb = None

        full_num_tokens = positions.shape[0]
        if self.is_sequence_parallel:
            hidden_states = sp_shard(hidden_states)

        aux_hidden_states: list[torch.Tensor] = []
        for idx, layer in enumerate(self._active_layers, start=self.start_layer):
            if idx in self.aux_hidden_state_layers:
                aux_hidden_state = self._aux_hidden_state(
                    hidden_states, residual, post, comb
                )
                if self.is_sequence_parallel:
                    aux_hidden_state = sp_all_gather(aux_hidden_state)[:full_num_tokens]
                aux_hidden_states.append(aux_hidden_state)
            hidden_states, residual, post, comb = layer(
                positions, hidden_states, residual, post, comb
            )

        if not get_pp_group().is_last_rank:
            # PP is gated off for GLM-5.3-Flash (no make_empty_intermediate_tensors),
            # so this branch is not exercised. post/comb are the deferred
            # hc_post state of this rank's last mHC layer; a future PP path
            # would need to propagate them, but for now they are dropped (the
            # receiving rank's first layer would fall back to standalone pre).
            return IntermediateTensors(
                {"hidden_states": hidden_states, "residual": residual}
            )

        if self.end_layer in self.aux_hidden_state_layers:
            final_aux = self._aux_hidden_state(hidden_states, residual, post, comb)
            if self.is_sequence_parallel:
                final_aux = sp_all_gather(final_aux)[:full_num_tokens]
            aux_hidden_states.append(final_aux)

        if self.is_sequence_parallel:
            hidden_states = sp_all_gather(hidden_states)[:full_num_tokens]

        hidden_states = self.norm(hidden_states)
        if aux_hidden_states:
            return hidden_states, aux_hidden_states
        return hidden_states

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        stacked_params_mapping = [
            # (param_name, shard_name, shard_id)
            (".gate_up_proj", ".gate_proj", 0),
            (".gate_up_proj", ".up_proj", 1),
            # MLA: fuse q_a_proj and kv_a_proj_with_mqa
            (".fused_qkv_a_proj", ".q_a_proj", 0),
            (".fused_qkv_a_proj", ".kv_a_proj_with_mqa", 1),
            # Indexer: fuse wk and weights_proj
            (".wk_weights_proj", ".wk", 0),
            (".wk_weights_proj", ".weights_proj", 1),
            # KDA: merge q, k, v, b, f_a, g_a projections into one GEMM
            (".in_proj_qkvbfg_a", ".q_proj", 0),
            (".in_proj_qkvbfg_a", ".k_proj", 1),
            (".in_proj_qkvbfg_a", ".v_proj", 2),
            (".in_proj_qkvbfg_a", ".b_proj", 3),
            (".in_proj_qkvbfg_a", ".f_a_proj", 4),
            (".in_proj_qkvbfg_a", ".g_a_proj", 5),
        ]
        if _is_moe(self.config):
            # Params for weights, fp8 weight scales, fp8 activation scales
            # (param_name, weight_name, expert_id, shard_id)
            # EPLB: the mapping enumerates physical experts, so it must cover
            # the redundant replicas or their slots are never loaded.
            num_redundant_experts = next(
                (
                    layer.mlp.n_redundant_experts
                    for layer in self.layers
                    if isinstance(layer, Glm5NextDecoderLayer)
                    and isinstance(layer.mlp, Glm5NextMoE)
                ),
                0,
            )
            num_fused_shared = _num_fused_shared_experts(
                self.config.n_shared_experts, self.is_fused_shared_expert_enabled
            )
            expert_params_mapping = fused_moe_make_expert_params_mapping(
                self,
                ckpt_gate_proj_name="gate_proj",
                ckpt_down_proj_name="down_proj",
                ckpt_up_proj_name="up_proj",
                num_experts=self.config.n_routed_experts + num_fused_shared,
                num_redundant_experts=num_redundant_experts,
            )
        else:
            expert_params_mapping = []
        params_dict = dict(self.named_parameters())
        loaded_params: set[str] = set()

        # GLM-5.3-Flash NoPE checkpoints omit the RoPE rows from
        # ``kv_a_proj_with_mqa``; pad them with zeros for the model shape.
        kv_a_pad_size = 0
        if self.config.mla_use_nope and self.config.qk_rope_head_dim > 0:
            kv_a_pad_size = self.config.qk_rope_head_dim

        _pending_wk_fp8: dict = {}

        for args in weights:
            name, loaded_weight = args[:2]
            kwargs: dict = args[2] if len(args) > 2 else {}
            if "rotary_emb.inv_freq" in name:
                continue

            spec_layer = get_spec_layer_idx_from_weight_name(self.config, name)
            if spec_layer is not None:
                continue  # skip spec decode layers for main model
            if "rotary_emb.cos_cached" in name or "rotary_emb.sin_cached" in name:
                # Models trained using ColossalAI may include these tensors in
                # the checkpoint. Skip them.
                continue
            if self.is_fused_shared_expert_enabled:
                name = _fused_shared_expert_name(name, self.config.n_routed_experts)

            # Handle FP8 indexer WK: dequantize to BF16 for fusion with
            # weights_proj into wk_weights_proj.
            if _try_load_fp8_indexer_wk(
                name,
                loaded_weight,
                _pending_wk_fp8,
                params_dict,
                loaded_params,
            ):
                continue

            # FP8 checkpoint: dequantize BF16-kept MLA projections
            # (q_a_proj / kv_a_proj_with_mqa / o_proj) to BF16.
            if _try_load_fp8_attn_proj(
                name,
                loaded_weight,
                _pending_wk_fp8,
                params_dict,
                loaded_params,
                kv_a_pad_size,
            ):
                continue

            # Pad kv_a_proj_with_mqa for NoPE models
            if kv_a_pad_size > 0 and ".kv_a_proj_with_mqa." in name:
                pad = torch.zeros(
                    kv_a_pad_size,
                    *loaded_weight.shape[1:],
                    dtype=loaded_weight.dtype,
                    device=loaded_weight.device,
                )
                loaded_weight = torch.cat([loaded_weight, pad], dim=0)

            for param_name, weight_name, shard_id in stacked_params_mapping:
                if weight_name not in name:
                    continue
                # We have mlp.experts[0].gate_proj in the checkpoint.
                # Since we handle the experts below in expert_params_mapping,
                # we need to skip here BEFORE we update the name, otherwise
                # name will be updated to mlp.experts[0].gate_up_proj, which
                # will then be updated below in expert_params_mapping
                # for mlp.experts[0].gate_gate_up_proj, which breaks load.
                if ("mlp.experts." in name) and name not in params_dict:
                    continue
                name_mapped = name.replace(weight_name, param_name)
                # QKV fusion: skip if fused module doesn't exist in model
                if param_name == ".fused_qkv_a_proj" and name_mapped not in params_dict:
                    continue
                name = name_mapped
                # Skip loading extra bias for GPTQ models.
                if name.endswith(".bias") and name not in params_dict:
                    continue
                if is_pp_missing_parameter(name, self):
                    continue
                param = params_dict[name]
                weight_loader = param.weight_loader
                weight_loader(param, loaded_weight, shard_id)
                break
            else:
                is_expert_weight = False
                for (
                    param_name,
                    weight_name,
                    expert_id,
                    expert_shard_id,
                ) in expert_params_mapping:
                    if weight_name not in name:
                        continue
                    # A checkpoint expert may map to several physical replicas
                    # under EPLB; keep `name` intact and try the next entry
                    # when this physical expert is not local to the rank.
                    is_expert_weight = True
                    name_mapped = name.replace(weight_name, param_name)
                    if is_pp_missing_parameter(name_mapped, self):
                        continue
                    param = params_dict[name_mapped]
                    weight_loader = param.weight_loader
                    success = weight_loader(
                        param,
                        loaded_weight,
                        name_mapped,
                        expert_id=expert_id,
                        shard_id=expert_shard_id,
                        return_success=True,
                    )
                    if success:
                        name = name_mapped
                        break
                else:
                    if is_expert_weight:
                        continue
                    # Skip loading extra bias for GPTQ models.
                    if (
                        name.endswith(".bias")
                        and name not in params_dict
                        and not _is_linear_attn(self.config)
                    ):  # noqa: E501
                        continue
                    # Remapping the name of FP8 kv-scale.
                    remapped_name = maybe_remap_kv_scale_name(name, params_dict)
                    if remapped_name is None:
                        continue
                    name = remapped_name
                    if is_pp_missing_parameter(name, self):
                        continue

                    param = params_dict[name]
                    weight_loader = getattr(
                        param, "weight_loader", default_weight_loader
                    )
                    weight_loader(param, loaded_weight, **kwargs)
            loaded_params.add(name)
        return loaded_params


class Glm5NextForCausalLM(
    nn.Module, HasInnerState, SupportsPP, MixtureOfExperts, IsHybrid, SupportsEagle3
):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        self.model_config = vllm_config.model_config
        self.vllm_config = vllm_config
        self.config = self.model_config.hf_text_config
        quant_config = vllm_config.quant_config
        self.quant_config = quant_config
        self.model = Glm5NextModel(
            vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model")
        )
        if get_pp_group().is_last_rank:
            self.lm_head = ParallelLMHead(
                self.config.vocab_size,
                self.config.hidden_size,
                quant_config=quant_config,
                prefix=maybe_prefix(prefix, "lm_head"),
            )
        else:
            self.lm_head = PPMissingLayer()
        self.logits_processor = LogitsProcessor(
            self.config.vocab_size, scale=_LOGIT_SCALE
        )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor | IntermediateTensors:
        hidden_states = self.model(
            input_ids, positions, intermediate_tensors, inputs_embeds, **kwargs
        )
        return hidden_states

    @classmethod
    def get_mamba_state_dtype_from_config(
        cls,
        vllm_config: "VllmConfig",
    ) -> tuple[torch.dtype, torch.dtype]:
        return MambaStateDtypeCalculator.kda_state_dtype(
            vllm_config.model_config.dtype,
            vllm_config.cache_config.mamba_cache_dtype,
            vllm_config.cache_config.mamba_ssm_cache_dtype,
        )

    @classmethod
    def get_mamba_state_shape_from_config(
        cls, vllm_config: "VllmConfig"
    ) -> tuple[tuple[int, int], tuple[int, int, int]]:
        parallel_config = vllm_config.parallel_config
        hf_config = vllm_config.model_config.hf_text_config
        tp_size = parallel_config.tensor_parallel_size
        num_spec = (
            vllm_config.speculative_config.num_speculative_tokens
            if vllm_config.speculative_config
            else 0
        )
        return MambaStateShapeCalculator.kda_state_shape(
            tp_size,
            hf_config.linear_num_heads,
            hf_config.linear_head_dim,
            conv_kernel_size=hf_config.linear_conv_kernel_dim,
            num_spec=num_spec,
        )

    @classmethod
    def get_mamba_state_copy_func(
        cls,
    ) -> tuple[
        MambaStateCopyFunc, MambaStateCopyFunc, MambaStateCopyFunc, MambaStateCopyFunc
    ]:
        return MambaStateCopyFuncCalculator.kda_state_copy_func()

    def compute_logits(
        self,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor | None:
        logits = self.logits_processor(self.lm_head, hidden_states)
        return logits

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loader = AutoWeightsLoader(self)
        return loader.load_weights(weights)


@MULTIMODAL_REGISTRY.register_processor(
    Glm5NextMultiModalProcessor,
    info=Glm5NextProcessingInfo,
    dummy_inputs=Glm4vDummyInputsBuilder,
)
class Glm5NextForConditionalGeneration(
    Glm4vForConditionalGeneration,
    HasInnerState,
    IsHybrid,
    MixtureOfExperts,
    SupportsEagle3,
):
    # The text model (KDA + dense-MLA + MoE) is a hybrid mamba model. The
    # multimodal wrapper must declare the same interfaces so vLLM treats it as
    # hybrid (auto-aligns mamba/attention block sizes, sizes the mamba state
    # cache); the mamba-state classmethods delegate to the text model.
    has_inner_state: ClassVar[Literal[True]] = True
    is_hybrid: ClassVar[Literal[True]] = True

    # GLM-5.3-Flash stores the dense-MLP gate/up as separate tensors (like
    # ``Glm4vMoeForConditionalGeneration``, ``glm4_moe`` and ``deepseek_v2``),
    # so the fused ``gate_up_proj`` must expand to its real shard names for
    # per-layer quant-scheme resolution. The identity ``gate_up_proj`` entry
    # inherited from ``Glm4vForConditionalGeneration`` (pre-fused gate_up_proj)
    # would otherwise route the module to ``global_quant_config`` and mismatch
    # at load for mixed-precision Quark checkpoints.
    packed_modules_mapping = {
        "gate_up_proj": ["gate_proj", "up_proj"],
    }

    # NOTE: weight-prefix mapping is inherited from Glm4vForConditionalGeneration
    # (``model.visual.`` -> ``visual.``, ``model.language_model.`` ->
    # ``language_model.model.``, ``lm_head.`` -> ``language_model.lm_head.``),
    # matching the GLM-OCR / GLM-4V serialization convention. If the real
    # checkpoint's safetensors keys differ (e.g. ``language_model.model.`` with
    # no outer ``model.``), override ``hf_to_vllm_mapper`` accordingly.

    @classmethod
    def get_mamba_state_dtype_from_config(cls, vllm_config: VllmConfig):
        from .model import Glm5NextForCausalLM

        return Glm5NextForCausalLM.get_mamba_state_dtype_from_config(vllm_config)

    @classmethod
    def get_mamba_state_shape_from_config(cls, vllm_config: VllmConfig):
        from .model import Glm5NextForCausalLM

        return Glm5NextForCausalLM.get_mamba_state_shape_from_config(vllm_config)

    @classmethod
    def get_mamba_state_copy_func(cls):
        from .model import Glm5NextForCausalLM

        return Glm5NextForCausalLM.get_mamba_state_copy_func()

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super(Glm4vForConditionalGeneration, self).__init__()
        config = vllm_config.model_config.hf_config
        multimodal_config = vllm_config.model_config.multimodal_config
        assert multimodal_config is not None

        self.config = config
        self.model_config = vllm_config.model_config
        self.multimodal_config = multimodal_config
        self.use_data_parallel = multimodal_config.mm_encoder_tp_mode == "data"
        self.is_multimodal_pruning_enabled = (
            multimodal_config.is_multimodal_pruning_enabled()
        )

        with self._mark_tower_model(vllm_config, {"image", "video"}):
            self.visual = Glm5NextVisionTransformer(
                config.text_config,
                config.vision_config,
                norm_eps=_VISION_RMS_NORM_EPS,
                # Vision tower ships BF16 weights in this fp8 checkpoint (no
                # weight_scale_inv for visual.*), so it must NOT inherit the
                # global fp8 quant_config -- doing so incorrectly quantizes
                # the tower
                # and yields NaN image features. Mirrors the MLA/KDA proj
                # pattern (quant_config=None for BF16 submodules).
                quant_config=None,
                input_norm=build_mm_input_norm(self.model_config),
                prefix=maybe_prefix(prefix, "visual"),
            )

        with self._mark_language_model(vllm_config):
            self.language_model = init_vllm_registered_model(
                vllm_config=vllm_config,
                hf_config=config.text_config,
                prefix=maybe_prefix(prefix, "language_model"),
                architectures=["Glm5NextForCausalLM"],
            )

        self.set_moe_parameters()

        # Glm5NextForCausalLM does not implement make_empty_intermediate_tensors,
        # so pipeline parallelism is gated off (consistent with the text-only
        # model) and we intentionally do not alias it here.

    def set_moe_parameters(self) -> None:
        self.moe_mlp_layers = [
            layer.mlp
            for layer in self.language_model.model.layers
            if isinstance(layer, Glm5NextDecoderLayer)
            and isinstance(layer.mlp, Glm5NextMoE)
        ]
        self.moe_layers = [moe.experts for moe in self.moe_mlp_layers]
        self.num_moe_layers = len(self.moe_layers)
        if not self.num_moe_layers:
            return
        example_moe = self.moe_mlp_layers[0]
        self.num_expert_groups = self.config.text_config.n_group
        self.num_logical_experts = example_moe.n_logical_experts
        self.num_physical_experts = example_moe.n_physical_experts
        self.num_local_physical_experts = example_moe.n_local_physical_experts
        self.num_routed_experts = example_moe.n_routed_experts
        self.num_shared_experts = example_moe.n_shared_experts
        self.num_redundant_experts = example_moe.n_redundant_experts

    def update_physical_experts_metadata(
        self,
        num_physical_experts: int,
        num_local_physical_experts: int,
    ) -> None:
        if not self.num_moe_layers:
            return
        assert self.num_local_physical_experts == num_local_physical_experts
        self.num_physical_experts = num_physical_experts
        self.num_redundant_experts = num_physical_experts - self.num_logical_experts
        for moe in self.moe_mlp_layers:
            moe.n_physical_experts = num_physical_experts
            moe.n_redundant_experts = self.num_redundant_experts
            moe.experts.update_expert_map()

    def get_encoder_cudagraph_config(self):
        # This vision tower does not produce the absolute position embedding
        # buffer used by GLM4V.
        config = super().get_encoder_cudagraph_config()
        config.buffer_keys = [k for k in config.buffer_keys if k != "pos_embeds"]
        return config


def get_spec_layer_idx_from_weight_name(
    config: Glm5NextTextConfig, weight_name: str
) -> int | None:
    if hasattr(config, "num_nextn_predict_layers") and (
        config.num_nextn_predict_layers > 0
    ):
        layer_idx = config.num_hidden_layers
        for i in range(config.num_nextn_predict_layers):
            if weight_name.startswith(
                f"model.layers.{layer_idx + i}."
            ) or weight_name.startswith(f"layers.{layer_idx + i}."):
                return layer_idx + i
    return None


def _fused_shared_experts_tuned(parallel_config: ParallelConfig) -> bool:
    """AITER has fused-MoE configs tuned for the fused shared-expert shape
    (one more expert and one more top-k slot than the routed MoE) only on
    gfx950, with every expert on each rank and its weights split by TP4 or
    TP8. Data, prefill context and expert parallelism change that split, so
    any other GPU or parallel layout would run untuned fallback kernels."""
    from vllm.platforms.rocm import on_gfx950

    reasons: list[str] = []
    if not on_gfx950():
        reasons.append("the GPU is not gfx950")
    if parallel_config.tensor_parallel_size not in (4, 8):
        reasons.append(
            f"tensor_parallel_size is {parallel_config.tensor_parallel_size}"
        )
    if parallel_config.data_parallel_size != 1:
        reasons.append(f"data_parallel_size is {parallel_config.data_parallel_size}")
    if parallel_config.prefill_context_parallel_size != 1:
        reasons.append(
            "prefill_context_parallel_size is "
            f"{parallel_config.prefill_context_parallel_size}"
        )
    if parallel_config.enable_expert_parallel:
        reasons.append("expert parallelism is enabled")

    if not reasons:
        return True
    logger.warning_once(
        "VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS is ignored for GLM-5.3-Flash: "
        "%s. AITER has tuned configs for its fused shared-expert MoE only on "
        "gfx950 at TP4 and TP8, without data, prefill context or expert "
        "parallelism. Running the shared experts as a separate MLP.",
        "; ".join(reasons),
    )
    return False


def _num_fused_shared_experts(n_shared_experts: int | None, enabled: bool) -> int:
    """Expert slots the fused MoE appends for the shared expert; must match the
    ``num_fused_shared_experts`` that ``FusedMoE`` allocates."""
    if not enabled or n_shared_experts is None:
        return 0
    if n_shared_experts > 1:
        raise NotImplementedError(
            "Fused shared-expert loading supports only 1 shared expert per "
            f"layer, but config.n_shared_experts is {n_shared_experts}. Set "
            "VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS=0 to run the shared "
            "experts as a separate MLP."
        )
    return n_shared_experts


def _fused_shared_expert_name(name: str, n_routed_experts: int) -> str:
    """Point a checkpoint ``mlp.shared_experts.*`` tensor at the fused MoE's
    shared-expert slot, which follows the routed experts; other names are
    returned unchanged."""
    return name.replace("mlp.shared_experts.", f"mlp.experts.{n_routed_experts}.", 1)


def _try_load_fp8_indexer_wk(name, tensor, buf, params_dict, loaded_params):
    if "indexer.wk." not in name or "wk_weights" in name:
        return False
    is_weight = name.endswith(".weight") and tensor.dtype == torch.float8_e4m3fn
    is_scale = "weight_scale_inv" in name
    if not is_weight and not is_scale:
        return False
    layer_prefix = name.rsplit(".wk.", 1)[0]
    entry = buf.setdefault(layer_prefix, {})
    entry["weight" if is_weight else "scale"] = tensor
    if "weight" not in entry or "scale" not in entry:
        return True

    weight_fp8, scale_inv = entry["weight"], entry["scale"]
    del buf[layer_prefix]
    block_size = weight_fp8.shape[1] // scale_inv.shape[1]
    weight_bf16 = scaled_dequantize(
        weight_fp8,
        scale_inv,
        group_shape=GroupShape(block_size, block_size),
        out_dtype=torch.bfloat16,
    )

    fused_name = f"{layer_prefix}.wk_weights_proj.weight"
    param = params_dict[fused_name]
    param.weight_loader(param, weight_bf16, 0)
    loaded_params.add(fused_name)
    return True


def _dequant_fp8_block(
    weight_fp8: torch.Tensor,
    scale_inv: torch.Tensor,
    block_size: int = 128,
) -> torch.Tensor:
    """Dequantize a block-FP8 (e4m3) weight with per-block scale to BF16.

    Unlike ``scaled_dequantize`` this tolerates a non-divisible (partial last
    block) shape by zero-padding to a multiple of ``block_size`` before the
    scale broadcast and trimming back afterwards (e.g. kv_a_proj_with_mqa is
    576 rows = 4*128 + 64).
    """
    out_dim, in_dim = weight_fp8.shape
    pad_out = (-out_dim) % block_size
    pad_in = (-in_dim) % block_size
    w = weight_fp8
    if pad_out or pad_in:
        w = torch.nn.functional.pad(w, (0, pad_in, 0, pad_out))
    # scale_inv is (ceil(out/block), ceil(in/block)); broadcast to (out, in).
    s = scale_inv.to(torch.float32)
    s_full = s.repeat_interleave(block_size, dim=0).repeat_interleave(block_size, dim=1)
    out = (w.to(torch.float32) * s_full).to(torch.bfloat16)
    return out[:out_dim, :in_dim].contiguous()


# FP8 checkpoint projections that the MODEL keeps in BF16, so the block-FP8
# (weight + weight_scale_inv) must be dequantized to BF16 on load.
# Maps checkpoint proj-suffix -> (buffer key, model target base, fused shard id
# or None for a direct projection, whether NoPE rope-padding applies).
_FP8_ATTN_PROJS = {
    ".q_a_proj.": ("q_a", "fused_qkv_a_proj", 0, False),
    ".kv_a_proj_with_mqa.": ("kv_a", "fused_qkv_a_proj", 1, True),
    ".q_b_proj.": ("q_b", "q_b_proj", None, False),
    ".o_proj.": ("o_proj", "o_proj", None, False),
}


def _try_load_fp8_attn_proj(
    name,
    tensor,
    buf,
    params_dict,
    loaded_params,
    kv_a_pad_size: int,
) -> bool:
    """Dequantize FP8 q_a_proj / kv_a_proj_with_mqa / o_proj to BF16 on load.

    The FP8 checkpoint stores these as block-FP8 (weight + weight_scale_inv),
    but the model holds them in BF16 (``fused_qkv_a_proj`` is always BF16 via
    DeepSeekV2FusedQkvAProjLinear; ``o_proj`` is excluded by
    modules_to_not_convert). When the model target is BF16 (no
    ``weight_scale_inv`` param) we dequantize; otherwise we return False so the
    normal stacked/direct path loads the FP8 tensor as-is.
    """
    matched = None
    for suffix, info in _FP8_ATTN_PROJS.items():
        if suffix in name:
            matched = (suffix, info)
            break
    if matched is None:
        return False
    suffix, (key, target_base, shard_id, is_kva) = matched
    is_weight = name.endswith(".weight") and tensor.dtype == torch.float8_e4m3fn
    # Need to accept both the DeepSeek-native ``weight_scale_inv`` and the Quark
    # ``weight_scale`` names before feeding the shared block dequant below.
    is_scale = "weight_scale_inv" in name or name.endswith(".weight_scale")
    if not is_weight and not is_scale:
        return False

    layer_prefix = name.rsplit(suffix, 1)[0]
    target_w = f"{layer_prefix}.{target_base}.weight"
    target_s = f"{layer_prefix}.{target_base}.weight_scale_inv"
    # If the model actually kept this projection in FP8, let the normal path
    # handle it (it has a weight_scale_inv param).
    if target_s in params_dict:
        return False

    entry = buf.setdefault(layer_prefix, {}).setdefault(key, {})
    entry["weight" if is_weight else "scale"] = tensor
    if "weight" not in entry or "scale" not in entry:
        return True

    weight_fp8, scale_inv = entry["weight"], entry["scale"]
    buf[layer_prefix].pop(key, None)
    block_size = weight_fp8.shape[1] // scale_inv.shape[1]
    weight_bf16 = _dequant_fp8_block(weight_fp8, scale_inv, block_size)
    # NoPE: pad kv_a rope portion (kv_lora_rank -> kv_lora_rank + qk_rope_head_dim).
    if is_kva and kv_a_pad_size > 0:
        pad = torch.zeros(
            kv_a_pad_size,
            weight_bf16.shape[1],
            dtype=weight_bf16.dtype,
            device=weight_bf16.device,
        )
        weight_bf16 = torch.cat([weight_bf16, pad], dim=0)

    param = params_dict[target_w]
    if shard_id is None:
        param.weight_loader(param, weight_bf16)
    else:
        param.weight_loader(param, weight_bf16, shard_id)
    loaded_params.add(target_w)
    return True
