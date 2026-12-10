# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Modified by Morrowmake for CMP 170HX support; see repository history.
"""Custom Sparse Attention Indexer layers."""

import os
import threading

import torch

from vllm.triton_utils import tl, triton

import vllm.envs as envs
from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.config import get_current_vllm_config_or_none
from vllm.distributed import get_dcp_group, get_tp_group
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.model_executor.custom_op import CustomOp
from vllm.model_executor.layers.indexer_topk import get_indexer_topk
from vllm.model_executor.layers.sparse_attn_indexer import (
    PrefillRowShard,
    _merge_dcp_topk_global,
    _reserve_row_shard_exchange_transient,
    as_fp32_logits,
)
from vllm.models.glm5next.common.sparse_indexer import (
    RADIX_TOPK_WORKSPACE_SIZE,
    _build_decode_scatter_indices,
    _decode_topk_seq_lens,
    _fill_causal_indices,
    _fill_short_decode_causal_indices,
    _gather_workspace_shapes,
    _scatter_decode_tokens_by_request,
    kv_cache_as_quant_view,
)
from vllm.models.glm5next.nvidia.ops import kpool_compress as kpool_ops
from vllm.models.glm5next.nvidia.ops.idx_glue_gates import use_glue_pos, use_glue_tail
from vllm.platforms import current_platform
from vllm.sm80.kernels.indexer.topk_tiefix_gate import (
    tiefix_decode_topk_,
    tiefix_topk_,
    use_sorted_topk,
    use_tiefix_topk,
)
from vllm.utils.deep_gemm import (
    fp8_fp4_mqa_logits,
    fp8_fp4_paged_mqa_logits,
    is_deep_gemm_supported,
    mqa_logits_mx_inputs,
    mqa_logits_use_mx_scales,
)
from vllm.utils.import_utils import has_cutedsl
from vllm.utils.torch_utils import (
    LayerNameType,
    _resolve_layer_name,
)
from vllm.v1.attention.backends.mla.indexer import (
    DeepseekV32IndexerMetadata,
)
from vllm.v1.attention.ops.common import pack_seq_triton, unpack_seq_triton
from vllm.v1.worker.workspace import current_workspace_manager

if current_platform.is_cuda_alike():
    from vllm import _custom_ops as ops

logger = init_logger(__name__)

_DEFER_AG_TLS = threading.local()


def set_deferred_indexer_ag_stream(stream):
    prev = getattr(_DEFER_AG_TLS, "stream", None)
    _DEFER_AG_TLS.stream = stream
    if stream is not None:
        _DEFER_AG_TLS.pending = None
    return prev


def pop_deferred_indexer_ag():
    p = getattr(_DEFER_AG_TLS, "pending", None)
    _DEFER_AG_TLS.pending = None
    return p


@triton.jit
def _expand_gathered_pools_direct_kernel(
    gathered_ptr,   # [4 * max_sz, n_groups] int16 or int32
    positions_ptr,  # [rows] int32 or int64
    out_ptr,        # [rows, out_cols] int32
    c0,
    c1,
    c2,
    max_sz,
    topk,
    out_cols,
    POOL_SIZE: tl.constexpr,
    BLOCK_COLS: tl.constexpr,
    g_s0,
    pos_s0,
    out_s0,
):
    row = tl.program_id(0)
    tile = tl.program_id(1)
    cols = tile * BLOCK_COLS + tl.arange(0, BLOCK_COLS)
    mask = cols < out_cols

    in_r0 = row < c0
    in_r1 = (row >= c0) & (row < c1)
    in_r2 = (row >= c1) & (row < c2)
    g_row = tl.where(
        in_r0,
        row,
        tl.where(
            in_r1,
            max_sz + (row - c0),
            tl.where(in_r2, 2 * max_sz + (row - c1), 3 * max_sz + (row - c2)),
        ),
    ).to(tl.int64)

    seq_len = tl.maximum(tl.load(positions_ptr + row.to(tl.int64) * pos_s0).to(tl.int32) + 1, 0)
    pool_len = seq_len // POOL_SIZE
    tail_start = pool_len * POOL_SIZE
    tail_count = seq_len - tail_start

    is_history = cols < topk
    g = cols // POOL_SIZE
    o = cols % POOL_SIZE
    pid = tl.load(
        gathered_ptr + g_row * g_s0 + g,
        mask=mask & is_history,
        other=-1,
    ).to(tl.int32)
    hist_out = tl.where(pid >= 0, pid * POOL_SIZE + o, -1)

    tail_off = cols - topk
    is_tail = (tail_off >= 0) & (tail_off < tail_count)
    tail_out = tl.where(is_tail, tail_start + tail_off, -1)

    result = tl.where(is_history, hist_out, tail_out)
    tl.store(out_ptr + row.to(tl.int64) * out_s0 + cols, result, mask=mask)


@triton.jit
def _expand_and_remap_gathered_pools_kernel(
    gathered_ptr,     # [4 * max_sz, n_groups] int16 or int32
    positions_ptr,    # [rows] int32 or int64
    req_id_ptr,       # [rows] int32
    block_table_ptr,  # [num_reqs, max_num_blocks_per_req] int32
    out_ptr,          # [rows, out_cols] int32
    c0,
    c1,
    c2,
    max_sz,
    topk,
    out_cols,
    max_num_blocks_per_req,
    BLOCK_SIZE: tl.constexpr,
    BLOCK_STRIDE_ROWS: tl.constexpr,
    POOL_SIZE: tl.constexpr,
    BLOCK_COLS: tl.constexpr,
    g_s0,
    pos_s0,
    req_s0,
    bt_stride0,
    bt_stride1,
    out_s0,
):
    row = tl.program_id(0)
    tile = tl.program_id(1)
    cols = tile * BLOCK_COLS + tl.arange(0, BLOCK_COLS)
    mask = cols < out_cols

    in_r0 = row < c0
    in_r1 = (row >= c0) & (row < c1)
    in_r2 = (row >= c1) & (row < c2)
    g_row = tl.where(
        in_r0,
        row,
        tl.where(
            in_r1,
            max_sz + (row - c0),
            tl.where(in_r2, 2 * max_sz + (row - c1), 3 * max_sz + (row - c2)),
        ),
    ).to(tl.int64)

    seq_len = tl.maximum(tl.load(positions_ptr + row.to(tl.int64) * pos_s0).to(tl.int32) + 1, 0)
    pool_len = seq_len // POOL_SIZE
    tail_start = pool_len * POOL_SIZE
    tail_count = seq_len - tail_start

    is_history = cols < topk
    g = cols // POOL_SIZE
    o = cols % POOL_SIZE
    pid = tl.load(
        gathered_ptr + g_row * g_s0 + g,
        mask=mask & is_history,
        other=-1,
    ).to(tl.int32)
    hist_out = tl.where(pid >= 0, pid * POOL_SIZE + o, -1)

    tail_off = cols - topk
    is_tail = (tail_off >= 0) & (tail_off < tail_count)
    tail_out = tl.where(is_tail, tail_start + tail_off, -1)

    tok = tl.where(is_history, hist_out, tail_out)

    req = tl.load(req_id_ptr + row.to(tl.int64) * req_s0).to(tl.int64)
    block_id = tok // BLOCK_SIZE
    inblock_off = tok % BLOCK_SIZE
    valid_block = (tok >= 0) & (block_id >= 0) & (block_id < max_num_blocks_per_req)
    base = tl.load(
        block_table_ptr + req * bt_stride0 + block_id.to(tl.int64) * bt_stride1,
        mask=mask & valid_block,
        other=0,
    )
    phys_val = tl.where(valid_block, base * BLOCK_STRIDE_ROWS + inblock_off, -1)
    tl.store(out_ptr + row.to(tl.int64) * out_s0 + cols, phys_val, mask=mask)


def _launch_expand_gathered_direct(
    gathered: torch.Tensor,
    positions: torch.Tensor,
    out: torch.Tensor,
    sizes: list[int],
    max_sz: int,
    pool_size: int,
    topk_tokens: int,
) -> None:
    rows = out.shape[0]
    out_cols = out.shape[1]
    c0 = sizes[0]
    c1 = c0 + sizes[1]
    c2 = c1 + sizes[2]
    BLOCK_COLS = 256
    n_tiles = triton.cdiv(out_cols, BLOCK_COLS)
    _expand_gathered_pools_direct_kernel[(rows, n_tiles)](
        gathered,
        positions,
        out,
        c0,
        c1,
        c2,
        max_sz,
        topk_tokens,
        out_cols,
        POOL_SIZE=pool_size,
        BLOCK_COLS=BLOCK_COLS,
        g_s0=gathered.stride(0),
        pos_s0=positions.stride(0),
        out_s0=out.stride(0),
        num_warps=4,
    )


def finish_deferred_indexer_ag_expand(pending: dict) -> None:
    ev_ag = pending.get("ev_ag")
    gathered = pending["gathered"]
    if ev_ag is not None:
        torch.cuda.current_stream(gathered.device).wait_event(ev_ag)
    buf = pending["topk_indices_buffer"]
    start = pending["num_decode_tokens"]
    end = pending["end"]
    _launch_expand_gathered_direct(
        gathered,
        pending["positions"][start:end],
        buf[start:end],
        pending["sizes"],
        pending["max_sz"],
        pending["index_kpool"],
        pending["topk_tokens"],
    )


def finish_deferred_indexer_ag_remap(
    pending: dict,
    req_id: torch.Tensor,
    block_table: torch.Tensor,
    block_size: int,
    block_stride_rows: int,
    out_cols: int = 2080,
) -> torch.Tensor:
    ev_ag = pending.get("ev_ag")
    gathered = pending["gathered"]
    if ev_ag is not None:
        torch.cuda.current_stream(gathered.device).wait_event(ev_ag)
    buf = pending["topk_indices_buffer"]
    start = pending["num_decode_tokens"]
    end = pending["end"]
    rows = end - start
    out_view = buf[start:end, :out_cols]
    sizes = pending["sizes"]
    c0 = sizes[0]
    c1 = c0 + sizes[1]
    c2 = c1 + sizes[2]
    BLOCK_COLS = 256
    n_tiles = triton.cdiv(out_cols, BLOCK_COLS)
    _expand_and_remap_gathered_pools_kernel[(rows, n_tiles)](
        gathered,
        pending["positions"][start:end],
        req_id,
        block_table,
        out_view,
        c0,
        c1,
        c2,
        pending["max_sz"],
        pending["topk_tokens"],
        out_cols,
        block_table.shape[1],
        BLOCK_SIZE=block_size,
        BLOCK_STRIDE_ROWS=block_stride_rows,
        POOL_SIZE=pending["index_kpool"],
        BLOCK_COLS=BLOCK_COLS,
        g_s0=gathered.stride(0),
        pos_s0=pending["positions"].stride(0),
        req_s0=req_id.stride(0),
        bt_stride0=block_table.stride(0),
        bt_stride1=block_table.stride(1),
        out_s0=out_view.stride(0),
        num_warps=4,
    )
    return out_view


def warmup_direct_expand_kernels(
    device: torch.device,
    block_size: int = 1152,
    topk_tokens: int = 2048,
    pool_size: int = 4,
    buf_cols: int = 2176,
) -> None:
    """Compile direct-to-buffer expand/remap Triton kernels at startup."""
    g16 = torch.full((4, topk_tokens // pool_size), -1, dtype=torch.int16, device=device)
    pos = torch.zeros(4, dtype=torch.int64, device=device)
    req = torch.zeros(4, dtype=torch.int32, device=device)
    bt = torch.zeros((1, 4), dtype=torch.int32, device=device)
    out = torch.empty((4, buf_cols), dtype=torch.int32, device=device)
    _launch_expand_gathered_direct(g16, pos, out, [1, 1, 1, 1], 1, pool_size, topk_tokens)
    _expand_and_remap_gathered_pools_kernel[(4, triton.cdiv(2080, 256))](
        g16,
        pos,
        req,
        bt,
        out[:, :2080],
        1,
        2,
        3,
        1,
        topk_tokens,
        2080,
        bt.shape[1],
        BLOCK_SIZE=block_size,
        BLOCK_STRIDE_ROWS=block_size,
        POOL_SIZE=pool_size,
        BLOCK_COLS=256,
        g_s0=g16.stride(0),
        pos_s0=pos.stride(0),
        req_s0=req.stride(0),
        bt_stride0=bt.stride(0),
        bt_stride1=bt.stride(1),
        out_s0=out.stride(0),
        num_warps=4,
    )


# kpool write helper: form pools from the current token batch and compress them
# into the index K cache via the fused Triton kernel.


def _kpool_compress_insert(
    k: torch.Tensor,
    gate_score: torch.Tensor,
    ape: torch.Tensor,
    kv_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    kpool: int,
    head_dim: int,
    round_scale: bool,
) -> None:
    """Pool ``kpool`` consecutive tokens into one fp8 K and write at pool slots.

    ``slot_mapping`` is pool-granular (compress_ratio == kpool on the spec):
    only the *last* token of each complete pool carries a valid (>=0) slot;
    intra-pool tokens are -1. Every position is treated as a pool-completion
    candidate and non-completions are masked off inside the kernel. Compacting
    the valid rows first costs two device syncs on the eager prefill path and
    buys nothing numerically. Assumes pool-aligned chunk starts.
    """
    n = slot_mapping.shape[0]
    # No pool can complete in a batch smaller than one pool; also keeps the
    # clamped gather indices below in bounds.
    if n < kpool:
        return
    pos = torch.arange(n, device=k.device)
    valid = slot_mapping >= 0
    # Drop pools whose start falls before the batch (leading padding); their
    # gate/k data is undefined anyway.
    write_mask = valid & (pos >= kpool - 1)
    offs = torch.arange(kpool, device=k.device)
    idx = (pos - (kpool - 1)).clamp_min(0)[:, None] + offs[None, :]
    kpool_ops.kpool_compress_and_write_cache(
        kv_cache,
        k[idx],  # [n, kpool, head_dim]
        gate_score[idx],
        ape,
        slot_mapping.to(torch.int64),
        pool_size=kpool,
        head_dim=head_dim,
        write_mask=write_mask,
        round_scale=round_scale,
        write_cache=True,
        return_compressed=False,
    )


@eager_break_during_capture
def sparse_attn_indexer_kpool(
    hidden_states: torch.Tensor,
    k_cache_prefix: LayerNameType,
    kv_cache: torch.Tensor,
    q_quant: torch.Tensor,
    q_scale: torch.Tensor | None,
    k: torch.Tensor,
    weights: torch.Tensor,
    quant_block_size: int,
    scale_fmt: str | None,
    topk_tokens: int,
    head_dim: int,
    max_pool_len: int,
    total_seq_lens: int,
    topk_indices_buffer: torch.Tensor,
    skip_k_cache_insert: bool,
    use_fp4_cache: bool = False,
    # kpool params (Plan-A: gate is consumed at write time and read back at
    # topk time to softmax-weight the pool).
    gate_score: torch.Tensor | None = None,
    compress_ape: torch.Tensor | None = None,
    index_kpool: int = 1,
    positions: torch.Tensor | None = None,
    # Paged tail cache (in-progress pool's raw K + gate score), replacing the
    # transient _DECODE_TAIL ring. tail_prefix resolves attn_metadata[tail_prefix]
    # for the tail group's token-granular slot_mapping. None on the dummy/profiling
    # path and when the tail cache is disabled.
    tail_kv_cache: torch.Tensor | None = None,
    tail_prefix: str | None = None,
    topk_backend: str = "auto",
    dcp_rank: int = 0,
    dcp_world_size: int = 1,
    cp_kv_cache_interleave_size: int = 1,
) -> torch.Tensor:
    # careful! this will be None in dummy run
    attn_metadata = get_forward_context().attn_metadata
    fp8_dtype = current_platform.fp8_dtype()
    k_cache_prefix = _resolve_layer_name(k_cache_prefix)

    # assert isinstance(attn_metadata, dict)
    if not isinstance(attn_metadata, dict):
        # Reserve workspace for indexer during profiling run
        values_spec, scales_spec = _gather_workspace_shapes(
            total_seq_lens, head_dim, fp8_dtype, use_fp4_cache
        )
        current_workspace_manager().get_simultaneous(
            values_spec,
            scales_spec,
            ((RADIX_TOPK_WORKSPACE_SIZE,), torch.uint8),
        )

        # Reserve profiler-visible memory for the worst-case decode logits,
        # whose shape is [B * next_n, max_pool_len]. This profiling branch
        # returns before invoking the logits kernel itself.
        cfg = get_current_vllm_config_or_none()
        worst_decode_tokens = 0
        if cfg is not None:
            sched = cfg.scheduler_config
            num_spec = (
                cfg.speculative_config.num_speculative_tokens
                if cfg.speculative_config is not None
                else 0
            )
            worst_decode_tokens = min(
                sched.max_num_seqs * (num_spec + 1),
                sched.max_num_batched_tokens,
            )
        # float32 logits -> 4 bytes/element; uint8 sentinel so elems == bytes.
        decode_logits_elems = worst_decode_tokens * max_pool_len * 4
        prefill_cap_elems = envs.VLLM_SPARSE_INDEXER_MAX_LOGITS_MB * 1024 * 1024
        max_logits_elems = max(decode_logits_elems, prefill_cap_elems)
        _ = torch.empty(
            max_logits_elems, dtype=torch.uint8, device=hidden_states.device
        )

        # The dummy run returns before exchange_topk executes, so reserve its
        # worst-case transient for the memory profile.
        _reserve_row_shard_exchange_transient(topk_indices_buffer, hidden_states.device)

        return topk_indices_buffer
    attn_metadata_narrowed = attn_metadata[k_cache_prefix]
    assert isinstance(attn_metadata_narrowed, DeepseekV32IndexerMetadata)
    slot_mapping = attn_metadata_narrowed.slot_mapping
    has_decode = attn_metadata_narrowed.num_decodes > 0
    has_prefill = attn_metadata_narrowed.num_prefills > 0
    num_decode_tokens = attn_metadata_narrowed.num_decode_tokens
    # Pools are the DCP sharding unit of the index K cache.
    pool_cp_interleave = (
        cp_kv_cache_interleave_size // max(index_kpool, 1)
        if dcp_world_size > 1
        else cp_kv_cache_interleave_size
    )

    # q_scale is required iff the FP4 cache path is enabled; the FP8 path
    # folds the Q scale into `weights` inside fused_indexer_q_rope_quant.
    if use_fp4_cache:
        assert q_scale is not None, "use_fp4_cache=True requires q_scale"
    else:
        assert q_scale is None, "q_scale must be None when use_fp4_cache=False"

    # During speculative decoding, k may be padded to the CUDA graph batch
    # size while slot_mapping only covers actual tokens. Truncate k to avoid
    # out-of-bounds reads in the kernel.
    num_tokens = slot_mapping.shape[0]
    if k is not None:
        k = k[:num_tokens]

    if not skip_k_cache_insert:
        assert not use_fp4_cache, "Unfused FP4 Insert is not supported yet"
        if index_kpool > 1 and gate_score is not None and compress_ape is not None:
            # kpool prefill write: pool kpool consecutive prefill tokens via
            # softmax(gate+ape)-weighted sum -> Hadamard -> fp8 -> pool slots.
            # Decode tokens (the first num_decode_tokens in the batch) cannot be
            # pooled here — their pool's earlier tokens are not in this batch —
            # so they are deferred to the tail-buffer kernel in has_decode.
            # compress_ratio == index_kpool makes slot_mapping pool-granular.
            n_prefill = num_tokens - num_decode_tokens
            if n_prefill > 0:
                # decode tokens are batched first; prefill tokens follow.
                prefill_slice = slice(num_decode_tokens, num_tokens)
                _kpool_compress_insert(
                    k[prefill_slice],
                    gate_score[prefill_slice],
                    compress_ape,
                    kv_cache,
                    slot_mapping[prefill_slice],
                    index_kpool,
                    head_dim,
                    round_scale=(scale_fmt is not None),
                )
                # Persist each request's incomplete prefill pool so decode can
                # finish it, including after PD transfer. Tail slots use
                # ``pos % ring`` within the request's tail block. Processing
                # only the batch's trailing tokens would miss all but the last
                # request in a multi-request prefill.
                if tail_kv_cache is not None and tail_prefix is not None:
                    tail_meta = attn_metadata.get(_resolve_layer_name(tail_prefix))
                    if tail_meta is not None:
                        assert isinstance(tail_meta, DeepseekV32IndexerMetadata)
                        kpool_ops.kpool_seed_tail_cache(
                            tail_kv_cache,
                            k[prefill_slice],
                            gate_score[prefill_slice],
                            tail_meta.slot_mapping[prefill_slice],
                            index_kpool,
                            head_dim,
                        )
        else:
            # standard: per-token fp8 quant + scatter (all tokens).
            assert scale_fmt is not None
            ops.indexer_k_quant_and_cache(
                k,
                kv_cache,
                slot_mapping,
                quant_block_size,
                "mxfp8" if mqa_logits_use_mx_scales() else scale_fmt,
            )

    # VLLM_AMPERE_DECODE_IDX_GLUE "glue": on a pure-decode batch whose rows all
    # go through the pool expansion, one kernel writes every buffer row this
    # fill covers (the expanded indices, -1 elsewhere), so the fill, the
    # int64/int32 casts, the +1 and the copy below are folded into it.
    fuse_tail = use_glue_tail(
        attn_metadata_narrowed,
        has_decode,
        has_prefill,
        index_kpool,
        positions,
        use_fp4_cache,
        topk_tokens,
    )
    # Pre-check whether the pure-prefill compact TP4 path will overwrite every
    # element of topk_indices_buffer[:hidden_states.shape[0]] directly; if so,
    # skip the redundant 75.5 MB `-1` memset.
    _prefill_meta_early = attn_metadata_narrowed.prefill if has_prefill else None
    _n_prefill_early = num_tokens - num_decode_tokens
    _short_prefill_early = False
    _row_shard_early = None
    _compact_early = False
    if has_prefill:
        assert _prefill_meta_early is not None
        if _prefill_meta_early.max_prefill_seq_len >= 0:
            _short_prefill_early = (
                _n_prefill_early > 0
                and positions is not None
                and _prefill_meta_early.max_prefill_seq_len <= topk_tokens
            )
        else:
            _short_prefill_early = (
                _n_prefill_early > 0
                and positions is not None
                and int(positions[num_decode_tokens:num_tokens].max().item()) + 1
                <= topk_tokens
            )
        if not _short_prefill_early:
            _row_shard_early = PrefillRowShard.from_metadata(
                _prefill_meta_early, num_decode_tokens
            )
        _compact_early = (
            _row_shard_early is not None
            and index_kpool > 1
            and not _short_prefill_early
            and len(_prefill_meta_early.chunks) > 0
            and sum(_row_shard_early.sizes) >= 64
            and max(_row_shard_early.sizes) > 0
            and os.environ.get("GLM5_COMPACT_INDEXER_EXCHANGE", "1") == "1"
        )
    _skip_buf_fill = (
        not has_decode
        and _compact_early
        and positions is not None
        and _row_shard_early is not None
        and len(_row_shard_early.sizes) == 4
        and (_row_shard_early.num_decode_tokens + sum(_row_shard_early.sizes))
        == hidden_states.shape[0]
    )
    if not fuse_tail and not _skip_buf_fill:
        topk_indices_buffer[: hidden_states.shape[0]] = -1
    if has_prefill:
        prefill_metadata = _prefill_meta_early
        assert prefill_metadata is not None
        short_prefill = _short_prefill_early
        if short_prefill:
            assert positions is not None
            _pos = positions[num_decode_tokens:num_tokens].to(torch.int32)
            _buf = topk_indices_buffer[num_decode_tokens:num_tokens]
            _fill_causal_indices(_buf, _pos)
        row_shard = _row_shard_early

        # 0-ULP bit-exact compact pool_topk exchange: when index_kpool > 1 and
        # row_shard is active, exchange the unexpanded pool_topk (width =
        # topk_tokens // index_kpool, int16 for S <= 131K else int32) via
        # HierNv12 all_gather (8x less traffic than expanded int32 all_gatherv!),
        # then expand (or expand+remap) directly into topk_indices_buffer.
        compact_pool_exchange = _compact_early
        padded_pool_topk = None
        compact_select_k = topk_tokens // index_kpool if index_kpool > 1 else topk_tokens
        if compact_pool_exchange:
            assert row_shard is not None
            max_sz = max(row_shard.sizes)
            use_i16 = (
                prefill_metadata.max_prefill_seq_len >= 0
                and (prefill_metadata.max_prefill_seq_len // index_kpool + 4) <= 32767
            )
            logger.info_once(
                "Compact sparse-indexer pool_topk exchange active "
                "(kpool=%d, select_k=%d, dtype=%s, max_sz=%d, sizes=%s)",
                index_kpool,
                compact_select_k,
                "int16" if use_i16 else "int32",
                max_sz,
                tuple(row_shard.sizes),
            )
            padded_pool_topk = torch.full(
                (max_sz, compact_select_k),
                -1,
                dtype=torch.int16 if use_i16 else torch.int32,
                device=q_quant.device,
            )

        # Get the full shared workspace buffers once (will allocate on first use).
        # Layout switches between FP8 (head_dim bytes + 4-byte fp32 scale) and
        # MXFP4 (head_dim/2 bytes packed + head_dim/MXFP4_BLOCK_SIZE ue8m0
        # scales) based on use_fp4_cache.
        workspace_manager = current_workspace_manager()
        values_spec, scales_spec = _gather_workspace_shapes(
            total_seq_lens, head_dim, fp8_dtype, use_fp4_cache
        )
        k_quant_full, k_scale_full = workspace_manager.get_simultaneous(
            values_spec,
            scales_spec,
        )
        for chunk in prefill_metadata.chunks if not short_prefill else ():
            # Under DCP this rank only gathers the pools it owns.
            assert chunk.local_cu_seq_lens is not None
            k_quant = k_quant_full[: chunk.max_local_total_seq_lens]
            k_scale = k_scale_full[: chunk.max_local_total_seq_lens]

            if not chunk.skip_kv_gather and chunk.local_total_seq_lens > 0:
                ops.cp_gather_indexer_k_quant_cache(
                    kv_cache,
                    k_quant,
                    k_scale,
                    chunk.block_table,
                    chunk.local_cu_seq_lens,
                )

            row_start, row_end = chunk.token_start, chunk.token_end
            cu_seqlen_ks, cu_seqlen_ke = chunk.cu_seqlen_ks, chunk.cu_seqlen_ke
            if row_shard is not None:
                narrowed = row_shard.narrow(chunk)
                if narrowed is None:
                    continue
                row_start, row_end, cu_seqlen_ks, cu_seqlen_ke = narrowed

            q_slice = q_quant[row_start:row_end]
            q_scale_slice = q_scale[row_start:row_end] if q_scale is not None else None
            # DeepGEMM scalar-type tags (zero-copy): MXFP4 values → int8
            # (kPackedFP4), scales → int32 squeezed to 1-D kv_sf / 2-D q_sf.
            if use_fp4_cache:
                q_slice_cast = q_slice.view(torch.int8)
                k_quant_cast = k_quant.view(torch.int8)
                k_scale_cast = k_scale.view(torch.int32).squeeze(-1)
            else:
                q_slice_cast = q_slice
                k_quant_cast = k_quant
                k_scale_cast = k_scale.view(
                    torch.int32 if mqa_logits_use_mx_scales() else torch.float32
                ).squeeze(-1)

            num_rows = q_slice.shape[0]
            row_starts = None
            if chunk.local_total_seq_lens > 0 and not is_deep_gemm_supported():
                # CUDA without DeepGEMM (e.g. Ampere): Triton kernel that
                # dequantizes the fp8 bytes in-kernel (bf16 MMA, fp32 accum).
                # Its logits are not compressed: row i spans K positions
                # [ks[i], ke[i]), which the DCP merge below does not take.
                from vllm.sm80.kernels.attention.triton_mqa_logits import (
                    fp8_mqa_logits as triton_fp8_mqa_logits,
                )

                assert not use_fp4_cache and dcp_world_size == 1, (
                    "The MXFP4 indexer cache and DCP need DeepGEMM"
                )
                logits = triton_fp8_mqa_logits(
                    q_slice_cast,
                    (k_quant_cast, k_scale_cast),
                    weights[row_start:row_end],
                    cu_seqlen_ks,
                    cu_seqlen_ke,
                )
                row_starts, row_ends = cu_seqlen_ks, cu_seqlen_ke
            elif chunk.local_total_seq_lens == 0:
                logits = q_slice.new_empty((num_rows, 0), dtype=torch.float32)
            else:
                q_scale_slice, chunk_weights = mqa_logits_mx_inputs(
                    q_slice_cast, q_scale_slice, weights[row_start:row_end]
                )
                # Compressed: row i starts at K position cu_seqlen_ks[i].
                row_ends = cu_seqlen_ke - cu_seqlen_ks
                logits = as_fp32_logits(
                    fp8_fp4_mqa_logits(
                        (q_slice_cast, q_scale_slice),
                        (k_quant_cast, k_scale_cast),
                        chunk_weights,
                        cu_seqlen_ks,
                        cu_seqlen_ke,
                        chunk.max_seqlen_k,
                    ),
                    row_ends,
                )

            # kpool: logits are pool-granular (compress_ratio == index_kpool),
            # so topk selects pools. We pick topk_tokens // kpool pools then
            # expand each pool back to its kpool constituent tokens.
            select_k = topk_tokens // index_kpool if index_kpool > 1 else topk_tokens
            if index_kpool > 1:
                pool_topk = torch.empty(
                    (num_rows, select_k), dtype=torch.int32, device=logits.device
                )
                topk_dst = pool_topk
            else:
                topk_dst = topk_indices_buffer[row_start:row_end, :topk_tokens]

            if logits.shape[1] == 0:
                topk_dst.fill_(-1)
            else:
                torch.ops._C.top_k_per_row_prefill(
                    logits,
                    torch.zeros_like(row_ends) if row_starts is None else row_starts,
                    row_ends,
                    topk_dst,
                    num_rows,
                    logits.stride(0),
                    logits.stride(1),
                    select_k,
                )
                if use_tiefix_topk() and os.environ.get("GLM5_PREFILL_SKIP_TIEFIX", "0") != "1":
                    # Boundary ties go to the lowest indices whatever the chunk shape.
                    tiefix_topk_(
                        logits,
                        topk_dst,
                        row_starts=row_starts,
                        row_ends=row_ends,
                        relative=True,
                        sort=use_sorted_topk(),
                    )
            # Local pool ids -> request-relative global pool ids.
            _merge_dcp_topk_global(
                logits,
                topk_dst,
                select_k,
                dcp_rank,
                dcp_world_size,
                pool_cp_interleave,
                row_starts=None,
            )
            # Free the fp32 logits before the next chunk allocates its own.
            # The buffer is [chunk_rows, compressed_context] and the metadata
            # builder sizes chunk_rows right up to
            # VLLM_SPARSE_INDEXER_MAX_LOGITS_MB (512 MiB by default), so
            # holding two of them live across the loop edge doubles the
            # transient peak of the indexer at long context.
            del logits

            if index_kpool > 1:
                if compact_pool_exchange:
                    assert row_shard is not None and padded_pool_topk is not None
                    lo_r = row_start - row_shard.start
                    hi_r = row_end - row_shard.start
                    padded_pool_topk[lo_r:hi_r].copy_(pool_topk)
                else:
                    pool_ids = pool_topk.to(torch.int64)
                    if positions is not None:
                        # Fused expand-pools + append-tail into one Triton kernel
                        # (replaces ~25 elementwise ops). seq_len is token-granular
                        # (pos+1); the kernel derives pool_len internally.
                        q_seq = positions[row_start:row_end].to(torch.int32) + 1
                        expanded = kpool_ops.expand_pools_and_append_tail(
                            pool_ids, q_seq, index_kpool
                        )
                    else:
                        valid = pool_ids >= 0
                        expanded = kpool_ops.expand_pools_to_tokens(
                            pool_ids, valid, topk_tokens, index_kpool
                        )
                    topk_indices_buffer[row_start:row_end, : expanded.shape[-1]] = expanded

        if compact_pool_exchange:
            assert row_shard is not None and padded_pool_topk is not None
            sizes = row_shard.sizes
            max_sz = max(sizes)
            end = row_shard.num_decode_tokens + sum(sizes)
            defer_s = getattr(_DEFER_AG_TLS, "stream", None)
            if (
                defer_s is not None
                and not has_decode
                and positions is not None
                and len(sizes) == 4
            ):
                # Run all_gather synchronously on s_comp (avoids s_comm SM/PCIe
                # contention with update_kv_cache) and defer ONLY the fused
                # expand+remap kernel to model.py (0-ULP bit-exact, 4.05x faster!).
                gathered = get_tp_group().all_gather(padded_pool_topk, dim=0)
                _DEFER_AG_TLS.pending = {
                    "ev_ag": None,
                    "gathered": gathered,
                    "sizes": sizes,
                    "max_sz": max_sz,
                    "positions": positions,
                    "index_kpool": index_kpool,
                    "topk_tokens": topk_tokens,
                    "topk_indices_buffer": topk_indices_buffer,
                    "num_decode_tokens": row_shard.num_decode_tokens,
                    "end": end,
                }
            else:
                gathered = get_tp_group().all_gather(padded_pool_topk, dim=0)
                if positions is not None and len(sizes) == 4:
                    _launch_expand_gathered_direct(
                        gathered,
                        positions[row_shard.num_decode_tokens : end],
                        topk_indices_buffer[row_shard.num_decode_tokens : end],
                        sizes,
                        max_sz,
                        index_kpool,
                        topk_tokens,
                    )
                else:
                    if all(sz == max_sz for sz in sizes):
                        pool_full = gathered
                    else:
                        pool_full = torch.cat(
                            [
                                gathered[r * max_sz : r * max_sz + sz]
                                for r, sz in enumerate(sizes)
                                if sz > 0
                            ],
                            dim=0,
                        )
                    pool_ids = pool_full.to(torch.int64)
                    if positions is not None:
                        q_seq = positions[row_shard.num_decode_tokens : end].to(torch.int32) + 1
                        expanded = kpool_ops.expand_pools_and_append_tail(
                            pool_ids, q_seq, index_kpool
                        )
                    else:
                        valid = pool_ids >= 0
                        expanded = kpool_ops.expand_pools_to_tokens(
                            pool_ids, valid, topk_tokens, index_kpool
                        )
                    topk_indices_buffer[
                        row_shard.num_decode_tokens : end, : expanded.shape[-1]
                    ] = expanded
        elif row_shard is not None:
            # The k-pool expansion appends the request's incomplete tail
            # (index_kpool - 1 entries) after the logical top-k history; those
            # columns are part of the attention index and are exchanged too.
            row_shard.exchange_topk(topk_indices_buffer, topk_tokens + index_kpool - 1)

    if has_decode:
        decode_metadata = attn_metadata_narrowed.decode
        assert decode_metadata is not None
        kv_cache_raw = kv_cache  # raw [num_blocks, block_size, head_dim+4] for writes
        kv_cache = kv_cache_as_quant_view(kv_cache, head_dim, use_fp4_cache)

        # Update the tail before reading logits; completed pools are compressed
        # into the slot supplied by slot_mapping.
        # Spec verification groups tokens by request and preserves position
        # order so each token is stashed before the next completes its pool.
        # Positions must remain token-granular because the kernel derives the
        # pool phase from ``pos % kpool`` and the tail index from ``pos % ring``.
        if (
            index_kpool > 1
            and gate_score is not None
            and compress_ape is not None
            and positions is not None
            and not skip_k_cache_insert
        ):
            num_requests = attn_metadata_narrowed.num_decodes
            # Kpool writes must recover the original request grouping after the
            # indexer's flattened decode path. Host metadata avoids a CUDA graph
            # sync when choosing the uniform or padded layout.
            per_req_lens = decode_metadata.per_req_decode_lens
            if per_req_lens is not None:
                use_uniform = (
                    decode_metadata.decode_is_uniform
                    and num_decode_tokens
                    == num_requests * decode_metadata.write_max_decode_len
                )
                group_lens = per_req_lens
                lmax = decode_metadata.write_max_decode_len
            else:
                # Legacy metadata without per-request lens: fall back to the
                # host-side requires_padding flag. Unreached now (per-request
                # lens is always populated for decode), kept defensive.
                use_uniform = not decode_metadata.requires_padding
                group_lens = decode_metadata.decode_lens
                lmax = int(decode_metadata.decode_lens.max().item())
            if not use_uniform:
                # Non-uniform decode_lens (mixed plain-decode + spec-verify, or
                # a variable MTP-verify batch): scatter actual tokens into a
                # padded [B, lmax] layout. int32 tensors can't go through
                # pack_seq_triton (float/uint8 only). The scatter indices are
                # shared by all five scatters below (and the tail slot one).
                scatter_idx = _build_decode_scatter_indices(
                    group_lens, num_requests, num_decode_tokens
                )
                dec_k = _scatter_decode_tokens_by_request(
                    k[:num_decode_tokens], 0, num_requests, lmax, scatter_idx
                )
                dec_gate = _scatter_decode_tokens_by_request(
                    gate_score[:num_decode_tokens],
                    0,
                    num_requests,
                    lmax,
                    scatter_idx,
                )
                dec_slot = _scatter_decode_tokens_by_request(
                    slot_mapping[:num_decode_tokens],
                    -1,
                    num_requests,
                    lmax,
                    scatter_idx,
                )
                dec_pos = _scatter_decode_tokens_by_request(
                    positions[:num_decode_tokens].to(torch.int32),
                    -1,
                    num_requests,
                    lmax,
                    scatter_idx,
                )
            else:
                next_n = num_decode_tokens // num_requests
                shape2 = (num_requests, next_n)
                dec_k = k[:num_decode_tokens].view(*shape2, head_dim)
                dec_gate = gate_score[:num_decode_tokens].view(*shape2, head_dim)
                dec_slot = slot_mapping[:num_decode_tokens].view(shape2)
                if use_glue_pos():
                    # The kpool kernel truncates its position load to int32.
                    dec_pos = positions[:num_decode_tokens].view(shape2)
                else:
                    dec_pos = (
                        positions[:num_decode_tokens].to(torch.int32).view(shape2)
                    )
            tail_meta = (
                attn_metadata.get(_resolve_layer_name(tail_prefix))
                if tail_prefix is not None
                else None
            )
            # Paged tail cache replaces the transient _DECODE_TAIL ring. Group
            # the tail group's token-granular slot_mapping per-request, mirroring
            # dec_slot / dec_pos, so the kernel gets each request's current-token
            # tail slot (block * ring + pos % ring).
            if tail_meta is not None:
                assert isinstance(tail_meta, DeepseekV32IndexerMetadata)
            if tail_meta is None or tail_kv_cache is None:
                dec_tail_slot = None
            elif not use_uniform:
                dec_tail_slot = _scatter_decode_tokens_by_request(
                    tail_meta.slot_mapping[:num_decode_tokens],
                    -1,
                    num_requests,
                    lmax,
                    scatter_idx,
                )
            else:
                dec_tail_slot = tail_meta.slot_mapping[:num_decode_tokens].view(shape2)
            # The compress kernel writes the raw fp8 cache (not the quant view);
            # pass the underlying kv_cache, not kv_cache_quant_view.
            if dec_tail_slot is not None:
                # Single batched launch over [num_requests, next_n] replaces the
                # per-token sequential loop. The kernel iterates each request's
                # tokens in position order internally, preserving the
                # pool-completion read-after-stash dependency that the loop
                # provided. Inputs are already grouped per request (uniform:
                # view; non-uniform: _scatter_decode_tokens_by_request padded to
                # [B, lmax]) — no per-token .contiguous() copies needed.
                kpool_ops.kpool_decode_update_and_maybe_write_cache_batched(
                    kv_cache_raw,
                    tail_kv_cache,
                    dec_tail_slot,
                    dec_k,
                    dec_gate,
                    compress_ape,
                    dec_slot,
                    dec_pos,
                    index_kpool,
                    head_dim,
                    round_scale=(scale_fmt is not None),
                )
        if current_platform.is_cuda_alike() and _fill_short_decode_causal_indices(
            topk_indices_buffer,
            positions,
            num_decode_tokens,
            attn_metadata_narrowed.max_seq_len,
            topk_tokens,
        ):
            return topk_indices_buffer
        decode_lens = decode_metadata.decode_lens
        if decode_metadata.requires_padding:
            # Padding also covers short chunked prefills classified as decode.
            # MXFP4 uses zero-byte padding so padded slots dequantize to zero.
            if q_scale is not None:
                padded_q_quant_decode_tokens = pack_seq_triton(
                    q_quant[:num_decode_tokens], decode_lens, pad_value=0
                )
                padded_q_scale = pack_seq_triton(
                    q_scale[:num_decode_tokens], decode_lens, pad_value=0
                )
            else:
                padded_q_quant_decode_tokens = pack_seq_triton(
                    q_quant[:num_decode_tokens], decode_lens
                )
                padded_q_scale = None
            padded_weights = pack_seq_triton(
                weights[:num_decode_tokens], decode_lens, pad_value=0
            ).reshape(-1, *weights.shape[1:])
        else:
            padded_q_quant_decode_tokens = q_quant[:num_decode_tokens].reshape(
                decode_lens.shape[0], -1, *q_quant.shape[1:]
            )
            if q_scale is not None:
                padded_q_scale = q_scale[:num_decode_tokens].reshape(
                    decode_lens.shape[0], -1, *q_scale.shape[1:]
                )
            else:
                padded_q_scale = None
            padded_weights = weights[:num_decode_tokens]
        # TODO: move and optimize below logic with triton kernels
        batch_size = padded_q_quant_decode_tokens.shape[0]
        next_n = padded_q_quant_decode_tokens.shape[1]
        num_padded_tokens = batch_size * next_n
        seq_lens = decode_metadata.seq_lens[:batch_size]
        # seq_lens is always 2D: (B, next_n) for native spec decode, (B, 1)
        # otherwise. deep_gemm fp8_fp4_paged_mqa_logits requires 2D context_lens;
        # the downstream topk kernels accept both 1D and 2D.
        padded_q_quant_cast = (
            padded_q_quant_decode_tokens.view(torch.int8)
            if use_fp4_cache
            else padded_q_quant_decode_tokens
        )
        padded_q_scale, decode_weights = mqa_logits_mx_inputs(
            padded_q_quant_cast, padded_q_scale, padded_weights[:num_padded_tokens]
        )
        # SM100 decode is varlen: one row and context length per token.
        if is_deep_gemm_supported():
            logits = fp8_fp4_paged_mqa_logits(
                (padded_q_quant_cast, padded_q_scale),
                kv_cache,
                decode_weights,
                seq_lens,
                decode_metadata.block_table,
                decode_metadata.schedule_metadata,
                max_model_len=max_pool_len,
                indices=decode_metadata.indices,
            )
            logits = as_fp32_logits(logits, seq_lens.view(-1))
        else:
            # CUDA without DeepGEMM (e.g. Ampere): Triton paged kernel over the
            # uint8 (D + 4)-byte cache with next_n Q rows per request and the
            # same (B, next_n) seq_lens layout. No scheduler metadata needed;
            # max_seq_len (token-granular, so an upper bound on the
            # pool-granular seq_lens) trims the tile grid.
            from vllm.sm80.kernels.attention.triton_mqa_logits import (
                fp8_paged_mqa_logits as triton_fp8_paged_mqa_logits,
            )

            assert not use_fp4_cache, (
                "MXFP4 indexer cache requires DeepGEMM (SM100/SM120)"
            )
            logits = triton_fp8_paged_mqa_logits(
                padded_q_quant_cast,
                kv_cache,
                padded_weights[:num_padded_tokens],
                seq_lens,
                decode_metadata.block_table,
                max_pool_len,
                max_seq_len=attn_metadata_narrowed.max_seq_len,
            )
        num_rows = logits.shape[0]
        # kpool: logits are pool-granular -> select topk_tokens//kpool pools,
        # then expand each pool back to its kpool tokens.
        select_k = topk_tokens // index_kpool if index_kpool > 1 else topk_tokens
        if index_kpool > 1:
            pool_topk = torch.empty(
                (num_rows, select_k), dtype=torch.int32, device=logits.device
            )
            topk_dst = pool_topk
        else:
            topk_dst = topk_indices_buffer[:num_padded_tokens, :topk_tokens]

        # Shared dispatcher with the DSA sparse indexer, so the kpool select
        # honors kernel_config.sparse_indexer_topk_backend and picks between
        # cooperative/persistent by batch size instead of always taking the
        # same kernel.
        get_indexer_topk(topk_backend)(
            logits,
            seq_lens,
            next_n,
            topk_dst,
            select_k,
            attn_metadata_narrowed.max_seq_len,
        )
        # Boundary ties go to the lowest indices, as after the prefill top-k.
        tiefix_decode_topk_(logits, topk_dst, seq_lens, next_n)
        _merge_dcp_topk_global(
            logits,
            topk_dst,
            select_k,
            dcp_rank,
            dcp_world_size,
            pool_cp_interleave,
        )

        # Resolve to token-level indices in the output buffer.
        if fuse_tail:
            from vllm.models.glm5next.nvidia.ops.idx_glue import (
                expand_pools_into_buffer,
            )

            assert positions is not None and not decode_metadata.requires_padding
            expand_pools_into_buffer(
                pool_topk,
                positions[: pool_topk.shape[0]],
                topk_indices_buffer,
                hidden_states.shape[0],
                index_kpool,
            )
            return topk_indices_buffer
        if index_kpool > 1:
            pool_ids = pool_topk.to(torch.int64)
            n = pool_topk.shape[0]
            # Decode seq_lens are pool-granular; recover token lengths from
            # positions using the padded [B, next_n] row layout when needed.
            if positions is not None:
                dec_seq = _decode_topk_seq_lens(
                    positions,
                    decode_lens,
                    num_decode_tokens,
                    batch_size,
                    next_n,
                    decode_metadata.requires_padding,
                )
            else:
                dec_seq = decode_metadata.seq_lens[:n]
                if dec_seq.ndim == 2:
                    dec_seq = dec_seq[:, -1]
                dec_seq = dec_seq.to(torch.int32)
            out = kpool_ops.expand_pools_and_append_tail(pool_ids, dec_seq, index_kpool)
        else:
            out = topk_dst

        if decode_metadata.requires_padding:
            # Drop padded query rows introduced by the next_n padding above.
            out = unpack_seq_triton(
                out.reshape(batch_size, -1, out.shape[-1]), decode_lens
            )
        topk_indices_buffer[: out.shape[0], : out.shape[-1]] = out

    return topk_indices_buffer


@CustomOp.register("sparse_attn_indexer_kpool")
class SparseAttnIndexerKpool(CustomOp):
    """Sparse Attention Indexer Custom Op Layer. This layer is extracted as a
    separate custom op since it involves heavy custom kernels like `mqa_logits`,
    `paged_mqa_logits` and `top_k_per_row`, etc. Those kernels maybe requires
    specific memory layout or implementation for different hardware backends to
    achieve optimal performance.

    For now, the default native path will use CUDA backend path. Other platform
    may requires add the corresponding Custom Op name `sparse_attn_indexer` to
    `custom_ops` in `CompilationConfig` to enable the platform specific path.
    """

    def __init__(
        self,
        k_cache,
        quant_block_size: int,
        scale_fmt: str,
        topk_tokens: int,
        head_dim: int,
        max_pool_len: int,
        max_total_seq_len: int,
        topk_indices_buffer: torch.Tensor,
        skip_k_cache_insert: bool = False,
        use_fp4_cache: bool = False,
        tail_cache=None,
    ):
        super().__init__()
        self.k_cache = k_cache
        self.tail_cache = tail_cache
        self.quant_block_size = quant_block_size
        self.scale_fmt = scale_fmt
        self.topk_tokens = topk_tokens
        self.head_dim = head_dim
        self.max_pool_len = max_pool_len
        self.max_total_seq_len = max_total_seq_len
        self.topk_indices_buffer = topk_indices_buffer
        self.skip_k_cache_insert = skip_k_cache_insert
        self.use_fp4_cache = use_fp4_cache
        if current_platform.is_cuda() and not is_deep_gemm_supported():
            if use_fp4_cache or mqa_logits_use_mx_scales():
                raise RuntimeError(
                    "Sparse Attention Indexer MXFP4 or MX-scaled (SM100) cache "
                    "requires DeepGEMM."
                )
            logger.info_once(
                "DeepGEMM is not usable on this device; the sparse attention "
                "indexer will use the Triton fp8 MQA-logits kernels."
            )
        _cfg = get_current_vllm_config_or_none()
        self.topk_backend = (
            _cfg.kernel_config.sparse_indexer_topk_backend
            if _cfg is not None
            else "auto"
        )
        _parallel = _cfg.parallel_config if _cfg is not None else None
        self._parallel_config = _parallel
        self._cp_kv_cache_interleave_size: int | None = None
        self.dcp_world_size = 1
        self.dcp_rank = 0
        if _parallel is not None and _parallel.decode_context_parallel_size > 1:
            if _parallel.prefill_context_parallel_size > 1:
                raise NotImplementedError(
                    "SparseAttnIndexerKpool does not support PCP+DCP."
                )
            self.dcp_world_size = _parallel.decode_context_parallel_size
            self.dcp_rank = get_dcp_group().rank_in_group
            if current_platform.is_cuda() and has_cutedsl():
                from vllm.model_executor.kernels.attention.dsa.dcp_indexer_cutedsl import (  # noqa: E501
                    _PACK_DCP_TOPK_CANDIDATES_KERNEL,
                    _STABLE_TOPK_FROM_GATHERED_CANDIDATES_KERNEL,
                )

                _PACK_DCP_TOPK_CANDIDATES_KERNEL.register_warmup()
                _STABLE_TOPK_FROM_GATHERED_CANDIDATES_KERNEL.register_warmup()

    @property
    def cp_kv_cache_interleave_size(self) -> int:
        """Resolved lazily like ``SparseAttnIndexer``: NIXL P/D can adjust it
        after the model is built, and the indexer metadata builder sees the
        adjusted value.
        """
        if self.dcp_world_size == 1:
            return 1
        if self._cp_kv_cache_interleave_size is None:
            assert self._parallel_config is not None
            value = self._parallel_config.cp_kv_cache_interleave_size
            if isinstance(get_forward_context().attn_metadata, dict):
                self._cp_kv_cache_interleave_size = value
            return value
        return self._cp_kv_cache_interleave_size

    def forward_native(
        self,
        hidden_states: torch.Tensor,
        q_quant: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        k: torch.Tensor,
        weights: torch.Tensor,
        *,
        gate_score: torch.Tensor | None = None,
        compress_ape: torch.Tensor | None = None,
        index_kpool: int = 1,
        positions: torch.Tensor | None = None,
    ):
        return self.forward_cuda(
            hidden_states,
            q_quant,
            k,
            weights,
            gate_score=gate_score,
            compress_ape=compress_ape,
            index_kpool=index_kpool,
            positions=positions,
        )

    def forward_cuda(
        self,
        hidden_states: torch.Tensor,
        q_quant: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        k: torch.Tensor,
        weights: torch.Tensor,
        *,
        gate_score: torch.Tensor | None = None,
        compress_ape: torch.Tensor | None = None,
        index_kpool: int = 1,
        positions: torch.Tensor | None = None,
    ):
        # FP8 path: single tensor (per-token scale is folded into `weights`).
        # FP4 path: (values, scales) tuple with scales required by the kernel.
        if isinstance(q_quant, tuple):
            q_values, q_scale = q_quant
        else:
            q_values, q_scale = q_quant, None
        return sparse_attn_indexer_kpool(
            hidden_states,
            self.k_cache.prefix,
            self.k_cache.kv_cache,
            q_values,
            q_scale,
            k,
            weights,
            self.quant_block_size,
            self.scale_fmt,
            self.topk_tokens,
            self.head_dim,
            self.max_pool_len,
            self.max_total_seq_len,
            self.topk_indices_buffer,
            self.skip_k_cache_insert,
            self.use_fp4_cache,
            gate_score,
            compress_ape,
            index_kpool,
            positions,
            self.tail_cache.kv_cache if self.tail_cache is not None else None,
            self.tail_cache.prefix if self.tail_cache is not None else None,
            self.topk_backend,
            self.dcp_rank,
            self.dcp_world_size,
            self.cp_kv_cache_interleave_size,
        )
