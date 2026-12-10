# Changelog

All notable changes to **`glm53-tp4-nvlink-170hx`** are documented in this file.

## [`v0.1.1`](https://github.com/kaka86mm/glm53-tp4-nvlink-170hx/compare/v0.1.0...v0.1.1) (2026-12-11) — Post-Publish Review Fixes

- **ops (`apply-to-recipe.sh`, `check-prereqs.sh`)**: Patch recipe `smoke.sh` KV regex (`GPU (\+ host )?KV cache size`) alongside `start.sh` so `./start.sh smoke` displays the HiSparse `11.23M` KV line; harden `check-prereqs.sh` CSV trimming and `pipefail` guards.
- **benchmarks (`test_*_l1.py`, `verify_m4_gates.py`)**: Replace container-only `/overlays` and `/nvlink-overlays` `sys.path` entries with repo-relative `../overlays` auto-discovery; move `argparse` in `verify_m4_gates.py` ahead of API calls so `--help` exits cleanly; document exact `docker run` L1 container invocation in EN/ZH READMEs.
- **assets & docs (`assets/glm53/*.svg`, `docs/NVLINK_UNLOCK*.md`)**: Fix text overflow in `architecture.svg` inner cards and tighten header/footer margins in `bench-en.svg` and `bench-zh.svg` (visually verified via rasterized previews); explicitly document `patches/cmp170hx-nvlink-vbios-override.patch` stacking on top of `cmpunlocker` (`615.71.09`).

## [`v0.1.0`](https://github.com/kaka86mm/glm53-tp4-nvlink-170hx/releases/tag/v0.1.0) (2026-12-10) — Exp 13 Hardened Production Release

Initial standalone public release of the **4× NVIDIA CMP 170HX Dual-NV12 TP=4** serving stack for **GLM-5.3-Flash (`320B MoE · W4A16 + DFlash2 k=7 · 524K context · 16×4MP vision`)** at the `230.00 W` power cap:

### Hardware & Interconnect Bringup (`patches/`)
- **Flashless CMP 170HX NVLink 3.0 Unlock (`patches/cmp170hx-nvlink-vbios-override.patch`)**: Patches NVIDIA open kernel module (`615.71.09` + `cmpunlocker`) to arm signed GSP-RM's `vbiosOverrideArgs` sysmem path, clearing the 12 VBIOS BIT `'I'` `nvLinkparam0` disable bits at driver load with zero SPI flash writes (`48/48` links @ `25 GB/s`, `425.4 + 425.8 = 851 GB/s` concurrent dual-island P2P, `0` Recovery Errors).
- **Symmetric `4× PCIe Gen3 x16` (`pcie_aspm=off`)**: Restores GPU 2 from ASPM-downgraded `x8` to `x16`, unlocking symmetric `50/50` cross-socket collectives (`+11%` prefill, `+2.7%` 1u decode).

### Collectives & Prefill Pipeline (`Exp 4 → Exp 9o`)
- **`HierNv12 v5/v6` (`overlays/host_shm_all_reduce.py`, `overlays/sm80_communicator.py`)**: Single-fence `st.global.cg` + `st.release.sys` intra-NV12 + cross-socket HostSHM AllReduce (`20.8–21.8 µs` BF16 decode), block-wise INT8 prefill AR (`36 → 19 MiB`, `rank_bit_diff=0`), and full-duplex `<=12 MiB` AllGather.
- **Token-Wise Ping-Pong TBO v3 + Prefill W8A8 (`overlays/model.py`)**: Overlaps all 4 per-layer half-AllReduces across `MB0/MB1` (`4608`-token microbatches) behind KDA causal split, full sparse MLA split, and compiled Marlin fast-dequant MoE (`overlays/marlin_prefill.py`), with prefill-only CUTLASS `sm_80` W8A8 dense projections (`M >= 320`).
- **Fused Prefill Kernels (`overlays/model.py`, `overlays/kda_checkpoint.py`, `overlays/sparse_indexer.py`, `overlays/kda_prefill.py`)**: `mHC V2` (1-term exact BF16 `hc_fn`, in-place `post_sq`, 2-barrier `pre_cvec_v2`, `1.39×`, `-17.5%` Joules/call), fused `kda_onorm_sig_int8_16x128` (`10.5×`), Triton KDA checkpoint export with exact `state_len = conv_size - 1` (`20.7×` 48K prefix cache), compact `int16` indexer exchange + fused `_expand_and_remap` (`4.05×`, `2080` slots), `128`-SM KDA `fwd_h` (`BV=16, nw=4, ns=3`, `1.30×`), and DFlash2 sliding-window prefill skip/trim.

### HiSparse `11.23M` Active / `19.06M` Host KV Expansion (`Exp 10 → Exp 12`)
- **Three Upstream Concurrency & CUDA-Graph Bug Fixes**: Fixed eager non-TBO `index_select` stream race (`overlays/index_group.py` — short-chunk `NaN` & `Xid 31`) and piecewise CUDA-graph capture crash (`overlays/mla_attention.py`, `overlays/gpu_v2_model_runner.py`).
- **Exp 11 Option A+B (`overlays/hisparse_fast_ops.py`, `overlays/hisparse_{runtime,worker,layout,binding}.py`, `overlays/sm80_kda.py`, `overlays/recover.py`, `overlays/recoverssm.py`)**: Fixed `eager_host_mirror=false` double-D2H & DFlash stall, added 4-rank parallel `1/4` D2H, moved to `block_size=2304`, added zero-spill SM80 `hisparse_resolve_residency_v2` (`46` regs, `0` spill, `7.4×` faster, chunked `<=4`-row Host LRU unlocking `DFlash2 K=7`), restored `1×` Mamba CPU metadata reuse (`17× → 1×`), and fused 17-group `MultiGroupKDACommitter` (`68 → 4` Triton launches, `12.6×`).
- **Exp 12 NUMA Interleave & Ring-Disjoint Pin (`overlays/hisparse_runtime.py`, `ops/apply-to-recipe.sh`)**: Balanced `200 GiB` shared host pool `50.00% / 50.00%` across dual NUMA sockets (`mpol=interleave`), with 4-way parallel `populate_shard` (`54.5 s`) and 4-phase Ring-Disjoint parallel `cudaHostRegister` (`48.2 s`, `3.8×` faster).

### Zero-Spill SM80 Decode Dense W8A16 & Hardening (`Exp 13`)
- **Zero-Spill 4-Kernel SM80 Extension (`overlays/w8a16_sm80_ops.py`, `overlays/thin_gemm_{init,concat,warmup}.py`)**: `16/16` kernels verified `0` stack frame / `0` spill stores / `0` spill loads under `-Xptxas -v` (`w8a16_gemv_kernel`, zero-barrier `w8a16_mma_kw_kernel` with PTX `__threadfence()` on `SPLIT_K > 1`, `w8a8_mma_kw_kernel`, `fast_row_quant_s8_kernel`), `_LANE[0]` workspace isolation, `VLLM_THIN_GEMM`/`VLLM_BATCH_INVARIANT` safety guards, and C++ alignment/contiguity validation.
- **Unified INT8 Sharing & BF16 Reclamation**: Shares 1:1 row-major INT8 weights between decode and prefill across `170` dense weights (keeping the `3` audited Layer-44 outliers in BF16), reclaiming `129` duplicate BF16 weights (`4,062.8 MiB/GPU` freed → **`11,234,881` active BF16 KV tokens / `21.43× @ 524K`**).
- **Calibrated `adaptive_k` & Measured Records**: `-1.24 ms/step` live `bs=1` intercept drop (`10,350.1` 24K / `10,277.0` 48K / `8,679` 405K cold prefill; `460.9` struct / `356.5` code / `184.4` prose / `212.5` 1500-tok 1u; `688.5` `C=8` mixed; `1,239.1` `C=32` mixed / `1,943.8` `C=32` struct; `DFlash2 accept_rate=0.548`; `0` errors / `0` Xids across M4 4/4, L2 3/3, 50K needle, KDA prefix cache, and 7-Filler real spill).
