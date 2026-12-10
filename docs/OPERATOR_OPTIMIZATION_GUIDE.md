# GLM-5.3-Flash 4× CMP 170HX (`sm_80`) Panoramic Operator & Kernel Engineering Guide

**English** · [简体中文](OPERATOR_OPTIMIZATION_GUIDE.zh-CN.md) · [Optimization Timeline](OPTIMIZATION.md) · [NVLink Unlock Guide](NVLINK_UNLOCK.md) · [Back to README](../README.md)

> **Scope**: Exp 4 → Exp 13 Hardened Production (`v0.1.0`, 34 overlays)  
> **Hardware**: 4× NVIDIA CMP 170HX (`sm_80` GA100, `80 GiB` HBM2e @ `~1,935 GB/s` measured peak, `122/128/128/124` SMs, `230.00 W` cap, 6× P3651 Dual-NV12, `4× PCIe Gen3 x16`)  
> **Core Contract**: **Zero register spill (`0` bytes stack/spill under `-Xptxas -v`)**, strict CUDA-Graph bitwise capture/replay safety, `0` NVRM Xids, Layer-44 outlier preservation in BF16, and full M4 `4/4` + L2 `3/3` + 50K Needle + 7-Filler HiSparse spill verification.

---

## Table of Contents

1. [First Principles: `sm_80` CMP 170HX Silicon Laws & `230 W` Dual Rooflines](#1-first-principles-sm_80-cmp-170hx-silicon-laws--230-w-dual-rooflines)
2. [Architectural Philosophy: Four-Regime `M` Operator Dispatch](#2-architectural-philosophy-four-regime-m-operator-dispatch)
3. [Compiler Discipline, Zero-Spill `ptxas -v` Audit & Weak PTX Memory Ordering](#3-compiler-discipline-zero-spill-ptxas--v-audit--weak-ptx-memory-ordering)
4. [Zero-Repack SM80 Decode Dense W8A16 + Unified BF16 Reclamation (`w8a16_sm80_ops.py`)](#4-zero-repack-sm80-decode-dense-w8a16--unified-bf16-reclamation-w8a16_sm80_opspy)
5. [Dual-NV12 Hierarchical Collectives (`HierNv12 v5/v6`, `host_shm_all_reduce.py`)](#5-dual-nv12-hierarchical-collectives-hiernv12-v5v6-host_shm_all_reducepy)
6. [Zero-Spill HiSparse Residency & Chunked `<=4`-Row Host LRU (`hisparse_fast_ops.py`)](#6-zero-spill-hisparse-residency--chunked-4-row-host-lru-hisparse_fast_opspy)
7. [KDA / RecoverSSM Multi-Group Fusion, 128-SM `fwd_h` & Prefill Checkpointing](#7-kda--recoverssm-multi-group-fusion-128-sm-fwd_h--prefill-checkpointing)
8. [Prefill & Decode `mHC V2`, `kda_onorm_sig_int8`, Sparse Indexer & Compiled Marlin MoE](#8-prefill--decode-mhc-v2-kda_onorm_sig_int8-sparse-indexer--compiled-marlin-moe)
9. [Counter-Intuitive Negative Results & Three-Tier Verification Gates](#9-counter-intuitive-negative-results--three-tier-verification-gates)
10. [Panoramic 34-Overlay Source Reference Table](#10-panoramic-34-overlay-source-reference-table)

---

## 1. First Principles: `sm_80` CMP 170HX Silicon Laws & `230 W` Dual Rooflines

1. **Asymmetric 122–128 SM Count & 40 MB L2 Sweet Spot**:
   - Unlocked CMP 170HX dies carry **`122–128` SMs** (significantly more than consumer/standard 108-SM A100-SXM4), paired with **`40 MB` L2 cache** and **`164 KiB` opt-in SMEM/SM** (`cudaFuncAttributeMaxDynamicSharedMemorySize`).
   - Schedules tuned for 108 SMs leave 12–16% of SMs idle on narrow grids (e.g., `thin_gemm` and `KDA fwd_h` launching 64 vs 128 CTAs). Setting `M_half = 4608` (`MAX_BATCHED = 9223`) keeps active microbatch intermediates cleanly inside the 40 MB L2 while halving chunk count.
2. **Register Residency Cliffs (`65,536` 32-bit regs / SM)**:
   - `<= 32` regs/thread: maximum occupancy (`64` warps/SM) — target for GEMV (`w8a16_gemv_kernel`, `25–32` regs) and row quantization (`fast_row_quant_s8_kernel`, `29` regs).
   - `46–80` regs/thread: `24–32` warps/SM — sweet spot for zero-barrier MMA (`w8a16_mma_kw_kernel`, `63–79` regs) and HiSparse residency (`hisparse_resolve_residency_v2`, `46` regs).
   - **Zero-Spill Invariant**: Any kernel spilling to local memory (`lmem`) suffers catastrophic HBM2e write-back contention during decode. All custom kernels enforce `0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads` under `-Xptxas -v`.
3. **Dual Rooflines Under the `230.00 W` Cap**:
   - **Decode (`M = 1..128`)**: Memory-bandwidth + launch/sync latency bound (`~1,935 GB/s` HBM2e peak; `21 µs` cross-socket AllReduce). Halving dense weight traffic (`BF16 → INT8`) cuts live `bs=1` step time by **`-1.24 ms/step`**.
   - **Sustained Cold Prefill (`24K–405K`)**: Energy-per-token bound at `230.00 W` (`~22.0 mJ/token`, GPU 2/3 dynamically clamped to `870–975 MHz`). Reducing Joules/token via W8A8 prefill, `mHC V2` (`-17.5%` J), `kda_onorm_sig_int8`, and DFlash2 SW skipping directly raises sustained throughput above `10,350 tok/s`.

---

## 2. Architectural Philosophy: Four-Regime `M` Operator Dispatch

GLM-5.3-Flash serves single-token greedy decode (`M = 1`), single-user DFlash2 `k = 7` verification (`M = 2..8`), `C = 8..32` concurrent verification (`M = 16..256`), and `9,216`-token TBO prefill (`M >= 320`). Dense projections share **one physical row-major `[N, K]` INT8 weight** across all four regimes with **zero repacking**:

```mermaid
flowchart TD
    In["Dense Linear Input Rows M (Row-Major [N, K] INT8 + [N] FP32 Scale)"] --> D1{"M == 1 ?"}
    D1 -->|"Yes"| R1["Regime I: 512B-Burst True W8A16 GEMV<br/>w8a16_gemv_kernel (25-32 regs, 0 spill)<br/>0 activation quant · up to 1,866 GB/s (1.98x lm_head)"]
    D1 -->|"No"| D2{"2 <= M <= 16 ?"}
    D2 -->|"Yes (DFlash k=3..7 / C=2..4)"| R2["Regime II: Zero-Barrier True W8A16 MMA<br/>w8a16_mma_kw_kernel (63-79 regs, 0 spill)<br/>L1-cached ldg_ca_u4 X + K-permuted mma.m16n8k16.bf16<br/>PTX __threadfence() on SPLIT_K>1 · 1.52-1.55x speedup"]
    D2 -->|"No"| D3{"17 <= M <= 256 ?"}
    D3 -->|"Yes (C=8..32 CUDA Graphs)"| R3["Regime III: Persistent Row Quant + W8A8 MMA / CUTLASS<br/>fast_row_quant_s8 (29 regs, 3.07 us, per-lane _LANE[0])<br/>w8a8_mma_kw (kda_o_proj M<=32) / cutlass_scaled_mm<br/>Narrow N=1024 non-reclaimed stays BF16 for M>12"]
    D3 -->|"No (M >= 320 Eager Prefill)"| R4["Regime IV: TBO v3 Prefill CUTLASS W8A8<br/>model.py reuses identical _w8a16_entry (0 dup VRAM!)<br/>K > 512 -> scaled_int8_quant + cutlass_scaled_mm<br/>Small-K shared_experts.down (K=512) stays BF16"]
```

---

## 3. Compiler Discipline, Zero-Spill `ptxas -v` Audit & Weak PTX Memory Ordering

### 3.1 Verified `ptxas -v` Register & Spill Audit

| Source Overlay | Kernel Symbol | Regs | SMEM | Stack / Spill | Measured Gain |
|---|---|---:|---:|---:|---|
| `overlays/w8a16_sm80_ops.py` | `w8a16_gemv_kernel` (`1/2/4` variants) | `25–32` | `0 B` | **`0 / 0 / 0`** | `-1.366 ms/step` (`1.73×`, `1,866 GB/s` `lm_head`) |
| `overlays/w8a16_sm80_ops.py` | `w8a16_mma_kw_kernel` (`SPLIT_K=1,2,4`) | `63–79` | `0–8 KiB` | **`0 / 0 / 0`** | `-1.160 ms` (`1.55×` `M=4`), `-1.114 ms` (`1.52×` `M=8`) |
| `overlays/w8a16_sm80_ops.py` | `w8a8_mma_kw_kernel` (`M <= 32`) | `74–90` | `~12 KiB` | **`0 / 0 / 0`** | `-0.473 ms` (`1.16×` `M=32`) |
| `overlays/w8a16_sm80_ops.py` | `fast_row_quant_s8_kernel` | `29` | `1 KiB` | **`0 / 0 / 0`** | `3.07 µs` per-row dynamic INT8 quant |
| `overlays/hisparse_fast_ops.py` | `hisparse_resolve_residency_v2` | `46` | `0` (fast) / `110.8 KiB` (Host) | **`0 / 0 / 0`** | `0.539 → 0.0728 ms` (`7.4×`), unlocks `K=7` |
| `overlays/model.py` | `kda_onorm_sig_int8_16x128` | `<= 40` | `~4 KiB` | **`0 / 0 / 0`** | `0.444 → 0.042 ms` (`10.5×`, `-164 ms/48K`) |
| `overlays/model.py` | `mhc_pre_cvec_bf16_4096` + `post_sqrsum` | `<= 64` | `~16 KiB` | **`0 / 0 / 0`** | `0.687 → 0.496 ms` (`1.39×`, `-17.5%` J) |

### 3.2 Critical Memory-Ordering & Isolation Fixes (Review Hardening)
1. **PTX Weak Memory Ordering in `SPLIT_K > 1` Reduction (`overlays/w8a16_sm80_ops.py`)**:
   - In `w8a16_mma_kw_kernel` and `w8a8_mma_kw_kernel`, each split-K CTA writes its partial FP32 tile to global scratch and signals completion via `atomicAdd(&done[tile], 1)`. Under PTX's weak global memory model, `atomicAdd` without a preceding fence does NOT guarantee prior global stores are visible to the last arriving CTA!
   - **Hardened Fix**: Placed explicit **`__threadfence()`** immediately before the `atomicAdd` arrival increment (and after reading the final arrival count), verified zero-flake under 50× repeated `SPLIT_K=4` stress in [`benchmarks/test_w8a16_sm80_l1.py`](../benchmarks/test_w8a16_sm80_l1.py).
2. **Thread-Local Lane Unboxing (`_LANE[0]`) & Safety Guards (`overlays/w8a16_sm80_ops.py`)**:
   - Fixed `_current_lane()` returning a 1-element list (`_LANE`) instead of scalar `int` (`_LANE[0]`) so lane-0 and lane-1 persistent CUDA-graph workspaces stay strictly disjoint during multi-stream overlap.
   - Added explicit `VLLM_THIN_GEMM=0` and `VLLM_BATCH_INVARIANT=1` bypass checks in `is_decode_w8a16_enabled()`, plus C++ contiguity and 16-byte alignment validation on entry.

---

## 4. Zero-Repack SM80 Decode Dense W8A16 + Unified BF16 Reclamation (`w8a16_sm80_ops.py`)

### 4.1 Why Zero-Repack Row-Major `[N, K]` Beats Marlin `uint8b128`
- Marlin `uint8b128` requires a dedicated repacked tensor copy (wasting `~2.2 GiB/GPU` because prefill CUTLASS W8A8 needs plain row-major `[N, K]` INT8) and measured **`0.62–0.98×` (slower than BF16 `thin_gemm`)** on GLM-5.3-Flash's narrow TP=4 dense shapes.
- By reading the **exact same `[N, K] int8` + `[N] fp32` weight** (`b_col = w_i8.t()`), `w8a16_sm80_ops.py` eliminates all duplicate weight memory:
  - Quantizes **`170` dense weights** (`2,198.0 MiB` INT8), keeps the **only 3 Layer-44 outlier weights** (`>1.5%` rel L2: `o_proj`, `shared_experts.up/down_proj`, `28 MiB/GPU`) in BF16, and **reclaims `129` duplicate BF16 weights (`4,062.8 MiB/GPU` freed)** inside `DeviceMemoryProfiler()` before `determine_available_memory()`.
  - `model.py:_w8a8_ensure_weight()` directly reuses `_w8a16_entry`, collapsing private prefill W8A8 cache from `1,798.4 MiB → 12.0 MiB` and adding **`+1.35M` active BF16 KV tokens** (`9.89M → 11.23M`).
  - Non-reclaimed narrow layers (`shared_experts.gate_up_proj`, `N=1024`) execute true W8A16 for `M <= 12` and fall back to their existing BF16 weight for `13 <= M < 320` (zero regression at `C=8..32`).

### 4.2 Zero-Barrier `w8a16_mma_kw_kernel` (`2 <= M <= 16`)
- Rather than staging `X` through SMEM with two `__syncthreads()` per K-tile, `w8a16_mma_kw_kernel` loads the tiny `M <= 16` activation rows directly via **L1-cached `ldg_ca_u4`** while double-buffering `W` INT8 vectors in registers, unpacking INT8 → BF16 in-register via `lop3`/bit-permute into K-permuted `mma.m16n8k16.f32.bf16` fragments — achieving **zero `__syncthreads()` inside the K-loop**, `63–79` registers, `0` spill, and **`1,665 GB/s` (`2.03×`)** on `lm_head` at `M = 8`.

---

## 5. Dual-NV12 Hierarchical Collectives (`HierNv12 v5/v6`, `host_shm_all_reduce.py`)

1. **Intra-Island NV12 + Cross-Socket HostSHM (`HierNv12 v5`)**:
   - Standard NCCL on a partial mesh (`GPU 0↔1` NV12, `GPU 2↔3` NV12, no NVLink across sockets) falls back to high-latency SHM rings. `overlays/custom_all_reduce.py` stands aside cleanly on partial meshes while `overlays/host_shm_all_reduce.py` runs a 3-stage hierarchical collective:
     1. **NV12 Reduce-Scatter** inside `(0,1)` and `(2,3)` at `425 GB/s` (splitting work `50/50` once `pcie_aspm=off` restores `4× Gen3 x16`).
     2. **Cross-Socket HostSHM Exchange** using SASS-verified `st.global.cg` stores + a **single `st.release.sys` flag** (`20.8–21.8 µs` end-to-end on `32–64 KiB` decode payloads).
     3. **NV12 All-Gather** back to both ranks.
2. **Block-Wise INT8 Prefill AllReduce (`HierNv12 v6`)**:
   - For prefill payloads `> 1 MiB`, Stage 1 fuses per-group-64 symmetric INT8 quantization (`36 MiB BF16 → 19 MiB INT8 + fp16 scale`) before writing HostSHM, and Stage 3 dequantizes identically on all ranks (`rank_bit_diff = 0`). Decode payloads (`<= 1 MiB`) remain 100% untouched exact BF16.
   - `AllGather` limit raised to `<= 12 MiB/rank` (`VLLM_HIER_AG_MAX_SIZE=12582912`) for full-duplex compact `int16` indexer exchange.

---

## 6. Zero-Spill HiSparse Residency & Chunked `<=4`-Row Host LRU (`hisparse_fast_ops.py`)

Stock `hisparse_resolve_residency` executed a 1-CTA serial scan across `15,232` SMEM atomics plus 60-cycle software `div.s32` for non-pow2 `block_size=2304` (`0.539 ms/step` across 11 layers) and overflowed SM80's `166,912 B` SMEM cap at `DFlash2 K=7` (`183,076 B`).

`overlays/hisparse_fast_ops.py` solves both in **`46` registers, `0` spill**:
- **Parallel All-Resident Fast Path (`0.0728 ms/step`, `7.4×` faster)**: Reads a 1-int GPU `all_resident_flag` (lazily toggled in `hisparse_worker.py` only when Host pages appear/clear → `0` overhead in steady state). When `1`, launches all `T` CTAs in parallel with `0` atomics, `0` SMEM touches, native `num_valid_rows` masking, and 3-instruction Granlund-Montgomery `FastDiv` (`umulhi + shr + mad`) for `block_size = 2304`. Flips `1 ↔ 0` seamlessly inside the exact same captured FULL CUDA Graph!
- **Chunked `<=4`-Row Host LRU Path (`K=7` Unlock)**: Splits each request's `q <= 8` rows into `<=4`-row chunks (`chunk_max_union = 8,704` → `110.8 KiB <= 163 KiB` SMEM). Because Phase 5 preserves remaining-evictable LRU order and `hot_size = 18,432 >= 8 × 2,176 = 17,408`, Chunk 1 can never evict Chunk 0's pinned rows (verified bit-exact across 3 consecutive full-spill steps in [`benchmarks/test_hisparse_v2_l1.py`](../benchmarks/test_hisparse_v2_l1.py)).

---

## 7. KDA / RecoverSSM Multi-Group Fusion, 128-SM `fwd_h` & Prefill Checkpointing

- **17-Group `_MultiGroupKDACommitter` (`overlays/recover.py`, `overlays/recoverssm.py`)**: `block_size=2304` creates 17 Mamba groups (`2` KDA layers/group). Replaced 17× per-group loops (`51` Triton launches + `17` redundant `launch_align_postprocess` = `68` launches/step) with 4 multi-group batched Triton kernels (`_kda_fold_plan_multi_kernel`, `_prepare_commit_plan_multi_kernel`, `_compact_conv_state_multi_kernel`, `_kda_recover_commit_multi_kernel`) with static `data_ptr` caching (**`68 → 4` launches/step**, `3.236 → 0.257 ms` = **`12.6×` faster**, verified bit-exact via [`benchmarks/test_multigroup_kda_l1.py`](../benchmarks/test_multigroup_kda_l1.py)).
- **`17× → 1×` CPU Metadata Reuse (`overlays/sm80_kda.py`)**: Kept `supports_update_block_table = True` under `RecoverSSM` and implemented `update_block_table()` to rebind per-group state indices without rebuilding `GDNAttentionMetadata` 17 times on CPU.
- **128-SM KDA `fwd_h` (`overlays/kda_prefill.py`)**: Switched `BV=16, num_warps=4, num_stages=3` to launch `128` CTAs instead of `64` (`0.304 → 0.233 ms`, `1.30×`, `0`-ULP exact).
- **Triton KDA Prefill Checkpoint Export (`overlays/kda_checkpoint.py`, `overlays/common_kda.py`)**: Fused `store_cache_checkpoints_kernel` exporting exact `state_len = self.conv_size - 1` (`3`, not padded `10`), yielding **`20.7×`** 48K prefix-cache speedups with bit-exact parity.

---

## 8. Prefill & Decode `mHC V2`, `kda_onorm_sig_int8`, Sparse Indexer & Compiled Marlin MoE

- **Prefill `mHC V2` + `kda_onorm_sig_int8_16x128` (`overlays/model.py`)**:
  - 1-term exact BF16 `hc_attn_fn`/`hc_ffn_fn` + in-place `mhc_post_sqrsum_bf16_4096` (saves `144 MiB` peak VRAM and `26.6 GB/chunk` allocator churn) + 2-barrier register-resident `mhc_pre_cvec_bf16_4096` (`0.687 → 0.496 ms`, `1.39×`, `-17.5%` Joules/call).
  - 1-warp-per-head `kda_onorm_sig_int8_16x128` fuses `RMSNormGated(128, sigmoid) + scaled_int8_quant` (`0.444 → 0.042 ms`, **`10.5×` faster**, `0 / 9,437,184` elements `>1` int8 step).
- **Decode Parallel-CTA `mHC + cvec` Gluon (`overlays/mhc_decode.py`)**: `grid=(M, 6)` overlaps 3-direction BF16 projection behind Sinkhorn (`-0.33 to -0.62 ms/step`, `M <= 128`).
- **Sparse Indexer & MLA (`overlays/sparse_indexer.py`, `overlays/indexer.py`, `overlays/sparse_prefill_mla.py`)**: Compact `int16` `pool_topk` exchange (`8×` less AllGather), fused `_expand_and_remap_gathered_pools_kernel` (`0.587 → 0.145 ms`, `4.05×`, `2080` slots, `0`-ULP), and `PRED_LOAD` enabled for both `2080` and `2176` slots.
- **Compiled Marlin Fast-Dequant & 128-SM `thin_gemm` (`overlays/marlin_prefill.py`, `overlays/thin_gemm_v74.py`)**: Enables compiled `(64, 512, 1)` + optimistic one-HFMA2 redo for TP=4 `N=512` (`1.23–1.31×`) and `134` `_CONFIG_OVERRIDES_128SM` entries gated on `num_sms() >= 100`.

---

## 9. Counter-Intuitive Negative Results & Three-Tier Verification Gates

Documented so nobody repeats dead ends on `sm_80` CMP 170HX:
1. **Marlin `uint8b128` for TP=4 Dense Decode**: Measured `0.62–0.98×` (slower than BF16 `thin_gemm`) + required a duplicate weight copy. Replaced by zero-repack `w8a16_sm80_ops.py` (`1.52–2.03×`).
2. **Naive Triton W8A16 & Per-CTA Tile Quant**: `0.62–1.18×` due to SMEM barrier latency and dequant overhead at `M <= 16`. Beaten decisively by zero-barrier `w8a16_mma_kw_kernel`.
3. **W8A8 on Small-`K` `shared_experts.down_proj` (`K=512`)**: Dynamic quant + INT8 (`0.130 ms`) is slower than BF16 (`0.098 ms`) at `230 W`. Keep `K <= 512` in BF16.
4. **Concurrent Overlapping `cudaHostRegister` Across 4 GPUs**: Calling `cudaHostRegister` simultaneously on identical mmap pages from 4 TP ranks triggers `nvidia.ko err=1`. Replaced with 4-phase **Ring-Disjoint** non-overlapping chunk pinning (`48.2 s` for `200 GiB`, `0` errors).
5. **Quantizing Layer-44 Outliers**: 324/327 dense weights have `<1.3%` rel L2 INT8 error, while Layer 44's `o_proj` and `shared_experts.up/down_proj` exceed `1.5%`. Excluding those 3 weights (`28 MiB/GPU`) keeps DFlash2 `accept_rate = 0.548` (exceeding BF16's `0.538`)!

---

## 10. Panoramic 34-Overlay Source Reference Table

| Overlay File (`overlays/`) | Container Mount Path (`/opt/vllm-src/...`) | Role & Milestone |
|---|---|---|
| `w8a16_sm80_ops.py` | `vllm/sm80/kernels/thin_gemm/w8a16_sm80_ops.py` | **Exp 13**: Zero-spill 4-kernel SM80 decode INT8 + PTX fence + 4.06 GiB BF16 reclaim |
| `thin_gemm_init.py` | `vllm/sm80/kernels/thin_gemm/__init__.py` | **Exp 13**: Dispatches `_w8a16_entry` inside `ampere_thin_gemm` |
| `thin_gemm_concat.py` | `vllm/sm80/kernels/thin_gemm/concat.py` | **Exp 13**: `_w8a16_entry` dispatch under `VLLM_THIN_GEMM_CONCAT=1` |
| `thin_gemm_warmup.py` | `vllm/sm80/kernels/thin_gemm/warmup.py` | **Exp 13**: Pre-capture warmup for persistent per-lane W8A16 workspaces |
| `hisparse_fast_ops.py` | `vllm/v1/hisparse/fast_ops.py` | **Exp 11**: Zero-spill SM80 `hisparse_resolve_residency_v2` (46 regs, 7.4×, K=7) |
| `sm80_kda.py` | `vllm/models/glm5next/nvidia/sm80_kda.py` | **Exp 11**: `update_block_table()` (`17× → 1×` Mamba CPU metadata build) |
| `recoverssm.py` | `vllm/v1/worker/gpu/model_states/recoverssm.py` | **Exp 11**: Multi-group `commit_recoverssm_multi_group` dispatch (`68 → 4`) |
| `recover.py` | `vllm/sm80/kernels/kda/recover.py` | **Exp 11**: `_MultiGroupKDACommitter` (`12.6×`) + `MAX_SEQS=32` + `MAX_FOLD_GROUPS=64` |
| `hisparse_runtime.py` | `vllm/v1/hisparse/runtime.py` | **Exp 11–12**: 4-way `populate_shard`, Ring-Disjoint pin (`48.2s`), `v2` residency wiring |
| `hisparse_worker.py` | `vllm/distributed/kv_transfer/kv_connector/v1/hisparse/worker.py` | **Exp 11**: 4-rank `1/4` D2H, lazy `all_resident_flag`, `eager_host_mirror=false` fix |
| `hisparse_layout.py` | `vllm/v1/hisparse/layout.py` | **Exp 11**: Halved `pack_budget` padding + `200 GiB` Host / `25.5 GiB` GPU HMA |
| `hisparse_binding.py` | `vllm/v1/hisparse/binding.py` | **Exp 11**: `block_size=2304` (`2×1152`) MLA + DFlash2 HiSparse binding |
| `index_group.py` | `vllm/v1/attention/backends/mla/index_group.py` | **Exp 10–11**: Bug A/B stream-race fix + single-layer `logical_topk_ready` skip |
| `model.py` | `vllm/models/glm5next/common/model.py` | **Exp 8–13**: Shared `_w8a16_entry`, TBO v3, `mHC V2`, `kda_onorm_sig_int8`, optional `cvec` |
| `mla_attention.py` | `vllm/model_executor/layers/attention/mla_attention.py` | **Exp 10**: Bug C fix (`@eager_break_during_capture` on `unified_mla_kv_cache_update`) |
| `gpu_v2_model_runner.py` | `vllm/v1/worker/gpu/model_runner.py` | **Exp 9–13**: `quantize_and_reclaim_dense_weights`, Bug C `attn_metadata` pass, DFlash SW skip |
| `config_vllm.py` | `vllm/config/vllm.py` | **Exp 10**: Enables `HiSparseConnector` under GLM-5.3-Flash hybrid KDA+MLA |
| `triton_mla_sparse.py` | `vllm/sm80/attention/triton_mla_sparse.py` | **Exp 10**: SM80 Triton sparse MLA wired with HiSparse physical KV views |
| `triton_mqa_logits.py` | `vllm/sm80/kernels/attention/triton_mqa_logits.py` | **Exp 10–11**: Paged MQA indexer logits (`tile_n=32`, supports `2304` & `4608` blocks) |
| `host_shm_all_reduce.py` | `vllm/sm80/distributed/host_shm_all_reduce.py` | **Exp 8–9**: `HierNv12 v5/v6` single-fence AR + INT8 prefill AR + `<=12 MiB` AG |
| `sm80_communicator.py` | `vllm/sm80/distributed/communicator.py` | **Exp 8–9**: Deferred AR hook for TBO + `HierNv12 v6` `AllGather` routing |
| `marlin_prefill.py` | `vllm/sm80/kernels/marlin_moe/prefill.py` | **Exp 9a**: Compiled `(64,512,1)` + optimistic one-HFMA2 redo for TP4 `N=512` |
| `kda_prefill.py` | `vllm/models/glm5next/nvidia/ops/kda_prefill.py` | **Exp 9l**: `TP4_MAX_TOKENS=13832`, `O_BV=64`, 128-SM `fwd_h` `BV=16, nw=4, ns=3` |
| `kda_checkpoint.py` | `vllm/model_executor/layers/mamba/kda_checkpoint.py` | **Exp 9j**: Fused Triton `store_cache_checkpoints_kernel` |
| `common_kda.py` | `vllm/models/glm5next/common/kda.py` | **Exp 9j**: Exact `state_len = self.conv_size - 1` KDA checkpoint export |
| `sparse_indexer.py` | `vllm/models/glm5next/nvidia/sparse_indexer.py` | **Exp 9h–9l**: Compact `int16` exchange + fused `_expand_and_remap` (`4.05×`, `2080` cols) |
| `indexer.py` | `vllm/v1/attention/backends/mla/indexer.py` | **Exp 9o–11**: `MultipleOf(index_kpool * 32)` + `MIN_TP_SHARD_ROWS=512` + `FIXED_COST=64` |
| `sparse_prefill_mla.py` | `vllm/sm80/kernels/attention/sparse_prefill_mla.py` | **Exp 9l**: Enables `PRED_LOAD` gather for both `2080` and `2176` index slots |
| `dflash_speculator.py` | `vllm/v1/worker/gpu/spec_decode/dflash/speculator.py` | **Exp 9j**: Trims final prefill chunk context to DFlash2 `2048`-tok sliding window |
| `mhc_decode.py` | `vllm/sm80/kernels/mhc/decode.py` | **Exp 8**: Parallel-CTA `grid=(M, 6)` Gluon `mHC + cvec` decode fusion (`M <= 128`) |
| `thin_gemm_v74.py` | `vllm/sm80/kernels/thin_gemm/thin_gemm_v74.py` | **Exp 8**: 122–128 SM `thin_gemm` retune (`134` `_CONFIG_OVERRIDES_128SM` entries) |
| `kda_decode.py` | `vllm/models/glm5next/nvidia/ops/kda_decode.py` | **Exp 8**: `RecoverSSM` / `KDA_FOLD` / `KDA_SMALL_STACK` unlocked to `MAX_SEQS=32` |
| `custom_all_reduce.py` | `vllm/distributed/device_communicators/custom_all_reduce.py` | **Exp 4**: Partial-mesh P2P guard (`CustomAllreduce` stands aside cleanly) |
| `shared_offload_region.py` | `vllm/v1/kv_offload/cpu/shared_offload_region.py` | **Exp 10–12**: Shared host offload mmap (`200 GiB` NUMA-interleaved pinned pool) |
