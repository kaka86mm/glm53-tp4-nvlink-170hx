# GLM-5.3-Flash Dual-NV12 TP=4 Engineering & Optimization Deep Dive (`v0.1.0` · Exp 4 → Exp 13)

**English** · [简体中文](OPTIMIZATION.zh-CN.md) · [Panoramic Operator & Kernel Guide](OPERATOR_OPTIMIZATION_GUIDE.md) · [NVLink Unlock Guide](NVLINK_UNLOCK.md) · [Back to README](../README.md)

This document chronicles the end-to-end systems, collective, memory-hierarchy, and `sm_80` kernel engineering from **Pre-NVLink PP=4** through **Exp 13 Hardened Production** on **4× NVIDIA CMP 170HX (`80 GiB` HBM2e, `230.00 W` cap unchanged, 6× P3651 Dual-NV12, `4× PCIe Gen3 x16`)**.

---

## 1. Hardware Envelope & Dual Rooflines (`230.00 W × 4`)

### 1.1 Silicon & Interconnect Topology
- **Compute**: 4× GA100-derived NVIDIA CMP 170HX (`sm_80`, unlocked to `80 GiB` HBM2e @ `1,493 GB/s` nominal / `~1,935 GB/s` measured peak; observed SM counts across 4 cards: `122, 128, 128, 124`).
- **Interconnect**: Dual-socket Intel Xeon E5 v4 (Broadwell-EP QPI) hosting two symmetric `NV12` islands:
  - **Socket 0 / NUMA 0**: `GPU 0 ↔ GPU 1` (`3× P3651` bridges, `12` NVLink 3.0 lanes @ `25 GB/s` = `273.2 GB/s` uni / `425.6 GB/s` bidir P2P).
  - **Socket 1 / NUMA 1**: `GPU 2 ↔ GPU 3` (`3× P3651` bridges, `12` NVLink 3.0 lanes @ `25 GB/s` = `273.3 GB/s` uni / `425.7 GB/s` bidir P2P).
  - **Cross-Socket**: Symmetric `4× PCIe Gen3 x16` (restored via `pcie_aspm=off`, fixing an ASPM `x8` downgrade on `GPU 2`), bridged by `HierNv12 v5/v6` HostSHM.
- **Thermodynamic Power Cap (`230.00 W` strictly unchanged)**:
  - **Decode Regime (`M = 1..128`)**: Memory-bandwidth and launch/collective-latency bound (`120–195 W` average draw, high boost clocks). Every millisecond saved in dense weight bandwidth (`w8a16_sm80_ops`), collective latency (`HierNv12 v5` `21 µs`), or host/kernel overhead (`hisparse_resolve_v2`, `MultiGroupKDA`, `sm80_kda`) converts directly into tokens/sec.
  - **Sustained Cold Prefill (`24K–405K`)**: Strictly pinned at the **`230.00 W` energy roofline** (`~1,200 Joules/GPU` per `54.4K` prompt = **`22.0 mJ/token`**). Under sustained load, 128-SM cards dynamically clock down to `870–975 MHz` to stay inside `230 W`. Therefore, breaking `10,000 tok/s` required **cutting total Joules per token** (W8A8 prefill, `mHC V2`, `kda_onorm_sig_int8`, compact indexer exchange, DFlash2 SW skip) while **overlapping cross-socket hops behind compute** (`TBO v3`).

---

## 2. Exp 4 → Exp 8: From `PP=4` to Dual-NV12 `TP=4` Decode Roofline

1. **Why `TP=4` Replaced `PP=4` & `PP=2+TP=2`**:
   - Pre-NVLink `PP=4` (`W4A16`) capped single-user decode at `213.3 / 108.8 / 63.4 tok/s` (`struct / code / prose`) and `C=8` at `366.5 tok/s` due to 1-GPU HBM bandwidth per layer.
   - Unlocking dual `NV12` + building `HierNv12` made `TP=4` immediately superior on interactive latency and concurrency (`440.3 / 344.2 / 161.1 tok/s` 1u in Exp 8), while Exp 9 recovered and beat `PP=4` on cold prefill (`8,492 / 9,194 → 10,350 / 10,277 tok/s`).
2. **Four Retained Exp 8 Decode Pillars**:
   - **`HierNv12 v5` Single-Fence AR & Full-Duplex AG** (`overlays/host_shm_all_reduce.py`, `overlays/sm80_communicator.py`): Intra-island NV12 reduce-scatter + SASS-verified `st.global.cg` + single `st.release.sys` cross-socket HostSHM exchange (`20.8–21.8 µs` at `32–64 KiB` decode payloads).
   - **Parallel-CTA `mHC + cvec` Gluon Fusion** (`overlays/mhc_decode.py`, `overlays/model.py`): `grid=(M, 6)` runs 3-direction BF16-rounded projection behind Sinkhorn (`diff_cu = 0.0`, `-0.33 to -0.62 ms/step`).
   - **122–128 SM `thin_gemm` Retune** (`overlays/thin_gemm_v74.py`): `134` `_CONFIG_OVERRIDES_128SM` entries gated on `num_sms() >= 100` (`-0.15 to -0.39 ms/step`).
   - **`MAX_SEQS=32` Scaling** (`overlays/recover.py`, `overlays/kda_decode.py`): Unlocked `RecoverSSM` / `KDA_FOLD` to 32 concurrent sequences with `mHC+cvec M <= 128` and `fused MoE router M <= 64`.

---

## 3. Exp 9a → Exp 9o: Breaking `10,000 tok/s` Cold Prefill at `230 W`

| Step | Change | `24K` (`27.2K`) | `48K` (`54.4K`) | Key Takeaway |
|---|---|---:|---:|---|
| **Exp 8** | `HierNv12 v5`, `MAX_BATCHED=4615`, GPU 2 at `PCIe x8` | `6,373` (`4.275s`) | `6,380` (`8.534s`) | Baseline `TP=4` |
| **Exp 9a** | **`pcie_aspm=off`** (`4× Gen3 x16`) + `50/50` split + compiled Marlin `(64,512,1)` fast-dequant | `7,057` (`3.861s`) | `7,067` (`7.705s`) | `+11%` prefill & `+2.7%` 1u immediately |
| **Exp 9b–9d** | Lossless **TBO v1→v2** (`MB0/MB1` causal KDA + split MLA + zero-copy mHC) + `MAX_BATCHED=9223` (`M_half=4608`) | `8,005` (`3.404s`) | `8,252` (`6.599s`) | `M_half=4608` hits 40 MB L2 sweet spot & halves chunk count |
| **Exp 9e–9f** | **TBO v3** + **Prefill-Only CUTLASS W8A8** (`M >= 320`) + **`HierNv12 v6` INT8 AR** (`36 → 19 MiB`) + full `mla_full_split` | `8,729` (`3.121s`) | `8,683` (`6.270s`) | Decode stays 100% BF16; `rank_bit_diff=0` |
| **Exp 9h** | **DFlash2 SW skip** (`SKIP_OUTSIDE_DFLASH_SW=1`) + compact `int16` indexer AG (`8×` smaller) + `MIN_TP_SHARD_ROWS=512` | `8,573` (`3.178s`) | `9,627` (`5.656s`) | `+1,000 tok/s` jump on multi-chunk prefill |
| **Exp 9j** | **Triton KDA checkpoint export** (`state_len = conv_size - 1` fix) + DFlash2 SW trim + `indexer.wq_b` W8A8 + `MOE_M0_AR_INT8=1` | `10,143` (`2.686s`) | `10,031` (`5.428s`) | **First `>10K` on both `24K` & `48K`!** |
| **Exp 9l–9o** | Fused `_expand_and_remap` (`4.05×`, `2080` slots) + KDA `fwd_h` `BV=16/ns=3` (`1.30×`) + **`mHC V2`** (`1.39×`, `-17.5%` J) + **`kda_onorm_sig_int8`** (`10.5×`) + `SHARD_FIXED_COST=64` | **`10,285`** (`2.649s`) | **`10,189`** (`5.343s`) | `GPU_UTIL=0.94` eliminates allocator OOM retries |

### Notable Bug & Physics Lessons in Exp 9
- **Triton KDA Checkpoint `state_len` Bug (`overlays/common_kda.py`)**: Under `num_speculative_tokens=7`, `conv_state.shape[-1]` is `10` (padded for spec slots), NOT `conv_size - 1 = 3`. Exporting all 10 columns corrupted prefix-cache hits; fixing `state_len = self.conv_size - 1` achieved `exact_match=True` with **`20.7×` speedup** on 48K prefix hits.
- **Small-`K` `shared_experts.down_proj` (`K=512`) stays BF16**: On `230 W`-clamped GPUs, per-token quant + INT8 `K=512` (`0.130 ms`) is slower than BF16 (`0.098 ms`). Gating W8A8 on `K > 512` avoids negative regressions.
- **`mHC V2` Audit**: Checkpoint inspection proved `hc_attn_fn` and `hc_ffn_fn` are exact `BF16 [24, 16384]` on disk — cutting cuBLAS FLOPs in half (`67.5 MiB` vs `132 MiB`) and fusing in-place `post_sqrsum` + 2-barrier register-resident `pre_cvec_v2` saved `202 ms` per 48K prompt.

---

## 4. Exp 10: HiSparse `>5M` KV Expansion & Three Upstream Bug Root-Causes

Enabling `HiSparseConnector` (`host_pool_gib=80`, `device_buffer_size=18432`, `eager_host_mirror=false`) expanded lossless BF16 KV from `2.02M` (`3.84×`) to **`6.11M` (`11.65× @ 524K`)**, exposing three severe upstream/fork bugs that we root-caused and fixed at source level:

1. **Bug A & Bug B (Short-Chunk `NaN` at `M ∈ [257..511]` + Multi-Request `Xid 31` `cudaErrorIllegalAddress`) — `overlays/index_group.py`**:
   - *Root Cause*: Every eager non-TBO batch (`257 <= M <= 511` or mixed batches `M > 256`) calls `HiSparseMLAIndexGroup.convert_logical_to_physical_topk` → `_convert_once(..., leader.batch_block_table(), ...)`. `leader.batch_block_table()` launches `self.block_table.index_select(...)` on `compute_stream` *after* `logical_topk_ready` was recorded, yet `_convert_once` only waited on `logical_topk_ready` without synchronizing `side_stream` against `compute_stream` or calling `record_stream`. `triton_convert_req_index_to_global_index` raced against `index_select` and read stale/freed physical block IDs.
   - *Fix*: Added `wait_compute_stream: bool = False` to `_convert_once` (`self.side_stream.wait_stream(compute_stream)` + `block_table.record_stream(self.side_stream)` outside capture) and passed `wait_compute_stream=True` from `HiSparseMLAIndexGroup`.
2. **Bug C (Piecewise CUDA Graph Crash at `pt ∈ [130..256]`) — `overlays/mla_attention.py` & `overlays/gpu_v2_model_runner.py`**:
   - *Root Cause*: Under `VLLM_USE_BREAKABLE_CUDAGRAPH=1` (`M <= 256`), `unified_mla_kv_cache_update` lacked `@eager_break_during_capture`, so `cache.dummy_batch == True` captured 0 KV-update kernels and skipped `prepare_kv_cache_update` on replay; simultaneously `gpu_v2_model_runner.py` omitted `attn_metadata=attn_metadata` in `kv_connector.pre_forward(...)` for `PIECEWISE/NONE` modes.
   - *Fix*: Added `@eager_break_during_capture` to `unified_mla_kv_cache_update` and forwarded `attn_metadata=attn_metadata` to `kv_connector.pre_forward(...)`.

---

## 5. Exp 11 (Option A+B, Inspired by `canoziia/vllm-sm80`): Zero-Penalty `9.36M` KV

Exp 10 traded `-7.9%` prefill (`10,285 → 9,472`) and `-12%` 1u struct (`451 → 397`, capped at `K=6`) for `6.11M` KV. Profiling (`py-spy` + CUDA Graph microbenchmarks) eliminated all five sources of HiSparse tax:

1. **Fixed `eager_host_mirror=false` Double-D2H & DFlash Stall (`overlays/hisparse_runtime.py`, `overlays/hisparse_worker.py`)**:
   - Upstream `is_hisparse_decode_batch` checked `max_query_len == 1`, returning `False` on *every* DFlash speculative decode step (`max_query_len=7/8`) and every prefill chunk — forcing `host_mirror_required=True`, per-step `state.event.synchronize()`, NumPy sorting, and `233.4 MB/chunk` redundant Rank-0 row-level D2H. Setting `host_mirror_required = attn_metadata is not None and self.runtime.eager_host_mirror` and bypassing row-mirror staging completely eliminated this stall.
2. **4-Rank Parallel `1/4 D2H` + `block_size=2304` + `120 GiB` Host Pool (`overlays/hisparse_{worker,binding,layout}.py`)**:
   - Sharded sealed-page D2H across all 4 TP ranks (`layer_index % 4 == tp_rank`, 3/3/3/2 layers into disjoint `LBNHC` slabs), synchronized via `dma_stream.synchronize() + tp_group.barrier()`.
   - Halved block size `4608 → 2304` (`2×1152` exact Mamba/SW/indexer alignment) and removed the `2 *` over-padding factor in `pack_budget`, expanding active KV to **`9.36M`** (`17.85×`) while halving KDA prefix-cache rounding waste (`48K` prefix hit `8.6× → 21.0×`).
3. **Zero-Spill SM80 `hisparse_resolve_residency_v2` (`overlays/hisparse_fast_ops.py`)**:
   - Replaced stock 1-CTA serial scan + 60-cycle software `div.s32` (`0.539 ms/step` across 11 layers) with a **`46`-register, `0`-spill** SM80 kernel featuring a GPU `all_resident_flag` parallel fast path (**`0.0728 ms/step`, `7.4×` faster**, zero atomics, 3-instruction Granlund-Montgomery `FastDiv`) and a **`<=4`-row chunked Host LRU path** (`110.8 KiB <= 163 KiB` SMEM) that **unlocked full `DFlash2 K=7` (`by_load=[7,5,3]`)** with zero eviction hazards (`hot_size = 18,432 >= 8 × 2,176 = 17,408`).
4. **Multi-Group Mamba CPU Metadata Reuse (`overlays/sm80_kda.py`)**:
   - `block_size=2304` creates 17 Mamba groups (`2` KDA layers/group). Re-enabling `supports_update_block_table = True` + implementing `update_block_table()` collapsed `GDNAttentionMetadataBuilder.build()` from **`17× → 1×`** on CPU (`-7 to -9 ms/step` decode, `-120 ms` across 6 prefill chunks).
5. **Fused 17-Group `_MultiGroupKDACommitter` (`overlays/recover.py`, `overlays/recoverssm.py`)**:
   - Collapsed 17 per-group commit loops + 17 redundant `launch_align_postprocess` calls from **`68 → 4` Triton launches/step** (`3.236 ms → 0.257 ms`, **`12.6×` faster** under `KDA_FOLD=1`, bit-exact).

---

## 6. Exp 12: Dual-Socket NUMA Interleave & Ring-Disjoint `200 GiB` Host Pinning

1. **Eliminating Socket-0 NUMA Skew (`ops/apply-to-recipe.sh`)**:
   - `/sys/devices/system/node/node*/meminfo` showed `99.5%` (`120.1 GiB`) of Exp 11's `/dev/shm` host pool allocated on Socket 0, forcing Socket 1's `GPU 2/3` across QPI for all Host KV transfers.
   - Switching container `/dev/shm` to `--tmpfs "/dev/shm:rw,nosuid,nodev,mode=1777,size=$SHM_SIZE,mpol=interleave"` balanced host KV to an exact **50.00% / 50.00%** split (`Node 0: 100.34 GiB`, `Node 1: 100.33 GiB`), lifting 405K cold prefill `8,279 → 8,592 tok/s (+313 tok/s)`.
2. **`200 GiB` Host Pool (`19.06M` Host KV) + Ring-Disjoint 4-Way Pin (`overlays/hisparse_runtime.py`)**:
   - Parallelized mmap page fault (`populate_shard=(rank, world)`, `54.5 s` for `200 GiB`) and replaced serial `cudaHostRegister` with **4-phase Ring-Disjoint parallel pinning** (strictly non-overlapping chunk buckets rotated across 4 phases with barriers — avoiding `nvidia.ko err=1` concurrent page-pinning collisions): **`199.98 GiB` pinned across all 4 GPUs in `48.2 s` (`3.8×` faster)**, dropping total boot time from `436 s (120 GiB)` to **`405 s (200 GiB)`**.

---

## 7. Exp 13 (Hardened Production): Zero-Spill SM80 Decode W8A16 + `4.06 GiB/GPU` BF16 Reclamation

1. **All-45-Layer TP=4 Outlier Audit**:
   - Audited all `327` dense target/DFlash2/`lm_head` BF16 weights: **`324/327`** exhibit `<1.3%` per-channel INT8 relative L2 error (`>= 38 dB` SNR, including `lm_head` at `0.917%` / `40.8 dB`). The **only 3 outlier weights** (`>1.5%` rel L2) reside in Layer 44 (`o_proj`, `shared_experts.up/down_proj`, `28 MiB/GPU`) and remain exact BF16.
2. **Unified 1:1 Row-Major INT8 Sharing & BF16 Reclamation (`overlays/w8a16_sm80_ops.py`, `overlays/gpu_v2_model_runner.py`, `overlays/model.py`)**:
   - Runs inside `DeviceMemoryProfiler()` right after `speculator.load_model()` and before `determine_available_memory()`: quantizes **`170` dense weights** (`2,198.0 MiB` INT8), reclaims **`129` duplicate BF16 weights** (**`4,062.8 MiB/GPU` freed**, retaining `weight.dtype == torch.bfloat16` via empty 1-D storage), and shares `_w8a16_entry` directly with `model.py:_w8a8_ensure_weight()` (shrinking private prefill W8A8 cache from `1,798.4 MiB → 12.0 MiB`).
   - Net `~3.6 GiB/GPU` (`~14.4 GiB` cluster-wide) freed expands GPU HMA from `10,195 → 11,593` blocks (`25.5 GiB` at `GPU_UTIL=0.915`) and active GPU+Host KV from **`9.89M → 11,234,881 tokens (`21.43× @ 524K`, `+1.35M` tokens)`**.
3. **Zero-Spill 4-Kernel SM80 Extension + Review Hardening**:
   - **`M = 1`**: `w8a16_gemv_kernel` (`25–32` regs, 0 spill, up to `1,866 GB/s` / `1.98×` on `lm_head`, `-1.366 ms/step`).
   - **`2 <= M <= 16`**: Zero-barrier `w8a16_mma_kw_kernel` (`63–79` regs, 0 spill, L1-cached `ldg_ca_u4` X loads + K-permuted `mma.m16n8k16.f32.bf16` + PTX `__threadfence()` before `atomicAdd` on `SPLIT_K > 1`: `-1.11 to -1.16 ms/step`, `1.52–1.55×`).
   - **`17 <= M <= 256`**: `fast_row_quant_s8_kernel` (`29` regs, `3.07 µs`, persistent per-lane workspace with `_LANE[0]` isolation) + `w8a8_mma_kw_kernel` / `cutlass_scaled_mm` (`-0.34 to -0.87 ms/step`).
   - **Empirically Re-Calibrated `adaptive_k`**: Live `bs=1` step time dropped from `8.268 + 0.863·k` (Exp 12) to **`7.03 + 0.944·k` (`-1.24 ms/step`!)**. Updating `costs` and `costs_multi` delivered all-time records across `24K` (`10,350`), `48K` (`10,277`), `405K` (`8,679`), `1u struct` (`460.9`), `1u prose` (`184.4`, `+18.9%`), `1500`-tok long-gen (`212.5`, `+16.2%`), `C=8 mixed` (`688.5`), `C=32 mixed` (`1,239.1`), `C=32 struct` (`1,943.8`), and **`DFlash2 accept_rate=0.548`**.
