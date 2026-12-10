<p align="center">
  <img src="assets/glm53/hero-banner.svg" alt="glm53-tp4-nvlink-170hx — GLM-5.3-Flash Dual-NV12 TP=4 on 4x CMP 170HX" width="100%"/>
</p>

<p align="center">
  <strong>English</strong> · <a href="README.zh-CN.md"><strong>简体中文</strong></a>
</p>

<p align="center">
  <a href="https://github.com/kaka86mm/glm53-tp4-nvlink-170hx/releases"><img alt="Release" src="https://img.shields.io/github/v/release/kaka86mm/glm53-tp4-nvlink-170hx?style=flat-square&amp;label=release&amp;labelColor=0f172a&amp;color=10b981"/></a>
  <a href="LICENSE"><img alt="License" src="https://img.shields.io/badge/license-Apache%202.0-38bdf8?style=flat-square&amp;labelColor=0f172a"/></a>
  <img alt="Hardware" src="https://img.shields.io/badge/hardware-4x%20CMP%20170HX%20(320GB%20HBM2e)-a78bfa?style=flat-square&amp;labelColor=0f172a"/>
  <img alt="CUDA" src="https://img.shields.io/badge/CUDA-sm__80%20%7C%20230W%20Cap-fbbf24?style=flat-square&amp;labelColor=0f172a"/>
  <img alt="Interconnect" src="https://img.shields.io/badge/interconnect-6x%20P3651%20Dual--NV12%20(48%2F48)-22d3ee?style=flat-square&amp;labelColor=0f172a"/>
  <img alt="Context" src="https://img.shields.io/badge/KV%20pool-11.23M%20active%20%2F%2019.06M%20host-6366f1?style=flat-square&amp;labelColor=0f172a"/>
  <img alt="Verification" src="https://img.shields.io/badge/gates-16%2F16%200--spill%20%7C%20M4%20%2B%207--Filler%20PASS-34d399?style=flat-square&amp;labelColor=0f172a"/>
</p>

<p align="center">
  Production <b>Dual-NV12 TP=4</b> serving stack, zero-spill <code>sm_80</code> CUDA/Triton/Gluon operator suite, and flashless CMP 170HX NVLink unlock for <b>GLM-5.3-Flash</b> (<code>320B MoE · W4A16 + DFlash2 k=7 · 524K context · 16×4MP vision</code>) on four <b>NVIDIA CMP 170HX</b> GPUs strictly at the <b>230 W power cap</b>.<br/>
  Built as a 34-file read-only overlay on top of <a href="https://github.com/Morrowmake/glm53-flash-cmp170hx-recipe">Morrowmake/glm53-flash-cmp170hx-recipe</a> (pinned <code>vllm-cmp170hx</code> image), unlocking <b>11.23M active / 19.06M host BF16 KV tokens</b> (<code>21.43× / 36.4× @ 524K</code>), <b>10,350 tok/s</b> cold prefill, <b>460.9 / 356.5 / 184.4 tok/s</b> single-user decode, and <b>1,944 tok/s</b> at <code>C=32</code>.
</p>

---

## Why 4× CMP 170HX Dual-NV12 + Why This Repo

- **Flashless CMP 170HX NVLink 3.0 Unlock (`48/48` links @ `25 GB/s`, `851 GB/s` agg. P2P)**: Stock CMP 170HX cards disable all 12 NVLink lanes via a single bit (`nvLinkparam0` bit 0) in the VBIOS BIT `'I'` table while hardware fuses (`OPT_NVLINK_DISABLE=0`) and 3× `IOCTRL` blocks remain intact. Our open-kernel patch [`patches/cmp170hx-nvlink-vbios-override.patch`](patches/cmp170hx-nvlink-vbios-override.patch) leverages signed GSP-RM's native `vbiosOverrideArgs` sysmem path to clear those 12 bits at driver load with **zero SPI flash writes and zero brick risk**, bringing up dual `NV12` islands (`GPU 0↔1` and `GPU 2↔3`, `425.4 + 425.8 = 851 GB/s` concurrent bidirectional P2P, `0` Recovery Errors). Pairing with `pcie_aspm=off` restores symmetric `4× PCIe Gen3 x16` for `50/50` cross-socket collectives.
- **`>10,350 tok/s` Cold Prefill at the `230 W` Energy Roofline (`Exp 9a–9o → Exp 13`)**: Combines token-wise ping-pong **TBO v3** (`MB0/MB1` `4608`-token microbatches overlapping all 4 per-layer half-AllReduces), **`HierNv12 v6`** (`st.release.sys` single-fence intra-NV12 + block-wise INT8 cross-socket HostSHM), prefill-only CUTLASS `sm_80` W8A8 dense projections, **`mHC V2`** (`1.39×`, `-17.5%` Joules/call), fused **`kda_onorm_sig_int8_16x128`** (`10.5×`), fused Triton KDA checkpoint export (`20.7×` 48K prefix cache), compact `int16` indexer exchange (`8×` less AllGather traffic), and `128`-SM KDA `fwd_h` + compiled Marlin fast-dequant — reaching **`10,350.1 tok/s`** (`24K`), **`10,277.0 tok/s`** (`48K`), and **`8,679 tok/s`** (`405K`).
- **`11.23M` Active / `19.06M` Host BF16 KV (`21.43× / 36.4× @ 524K`) with Zero Prefill/Decode Penalty (`Exp 10–13`)**: Fixes three critical upstream HiSparse/vLLM concurrency & CUDA-graph bugs (short-chunk `NaN`, multi-request `Xid 31`, piecewise capture crash), eliminates double-D2H stalls (`eager_host_mirror=false` + 4-rank `1/4` parallel D2H), adds zero-spill SM80 **`hisparse_resolve_residency_v2`** (`46` regs, `0` spill, `7.4×` faster, chunked `<=4`-row Host LRU unlocking `DFlash2 K=7`), fuses 17-group **`MultiGroupKDACommitter`** (`68 → 4` Triton launches, `12.6×`), and balances a **`200 GiB` NUMA-interleaved shared pinned host pool** (`100.34 GiB` Node 0 / `100.33 GiB` Node 1) pinned in **`48.2 s`** via 4-phase **Ring-Disjoint `cudaHostRegister`**.
- **Zero-Spill SM80 Decode Dense W8A16 + Unified BF16 Reclamation (`Exp 13 Hardened`)**: Quantizes `170` dense weights (leaving the `3` audited Layer-44 outliers in exact BF16), shares 1:1 row-major `[N, K]` INT8 weights across decode and prefill, reclaims `129` duplicate BF16 weights (**`4,062.8 MiB/GPU`** freed → **`+1.35M` active KV tokens**), and executes a 4-kernel zero-spill SM80 extension (**`16/16` kernels `0` spill** under `-Xptxas -v`, PTX `__threadfence()` on `SPLIT_K > 1`) — cutting live `bs=1` step latency by **`-1.24 ms/step`** (`8.27 → 7.03 ms` intercept), pushing `1u prose` **`+18.9%`** (`184.4 tok/s`), `1500`-tok long-gen **`+16.2%`** (`212.5 tok/s`), `1u struct` to **`460.9 tok/s`**, `C=8 mixed` to **`688.5 tok/s`**, and `C=32` to **`1,239.1` (mixed) / `1,943.8` (struct) tok/s** with **`DFlash2 accept_rate=0.548`** (higher than BF16).

---

## Measured Performance (`v0.1.0` · Exp 13 Hardened)

<p align="center">
  <img src="assets/glm53/bench-en.svg" alt="GLM-5.3-Flash Dual-NV12 TP=4 Benchmark Comparison" width="100%"/>
</p>

> [!NOTE]
> **Testbed & Methodology**: Dual-socket Intel Xeon E5 v4 (Broadwell-EP) + **4× NVIDIA CMP 170HX** (`80 GiB` HBM2e, `122/128/128/124` SMs, **`230.00 W` cap unchanged**, `4× PCIe Gen3 x16` via `pcie_aspm=off`), **6× P3651 bridges** (`48/48` NVLink @ `25 GB/s`, `0` Recovery Errors), `200 GiB` NUMA-interleaved `/dev/shm` (`mpol=interleave`). Model: `canada-quant/GLM-5.3-Flash-W4A16-MTP` + `incoai/GLM-5.3-Flash-DFlash2` (`num_speculative_tokens=7`, `by_load=[7,5,3]`, `524K` ctx, `MAX_SEQS=32`, `MAX_BATCHED=9223`, `16×4MP` vision). All timings are client wall-clock (`temperature=0`, `400` completion tokens) via [`benchmarks/bench_glm53.py`](benchmarks/bench_glm53.py).

### 1. End-to-End Serving Benchmarks (Pre-NVLink PP=4 → Exp 9o → Exp 12 → Exp 13)

| Workload | Pre-NVLink `PP=4` (EXL3 4bpw) | Pre-NVLink `PP=4` (W4A16) | Exp 9o (`TP=4` GPU-Only KV) | Exp 12 (`9.89M` Active / `19.06M` Host) | **Exp 13 Production (`11.23M` Active / `19.06M` Host)** | Gain vs `PP=4` W4A16 | Verification / Command |
|---|---:|---:|---:|---:|---:|---:|---|
| **Active / Host KV (`@ 524K`)** | `~4.5M` | `2.43M` (`262K`) | `2.02M` (`3.84×`) | `9.89M` / `19.06M` | **`11.23M` (`21.43×`) / `19.06M` (`36.4×`)** | **`5.58×` vs Exp 9o** | `4.06 GiB/GPU` BF16 reclaimed |
| **Cold Prefill `24K`** (`27,238` tok) | `~2,077 t/s` | `8,492.0 t/s` | `10,285.2 t/s` | `10,328.4 t/s` | **`10,350.1 t/s` (`2.632 s`)** | **`+21.9%`** | `bench_glm53.py` (run 2) |
| **Cold Prefill `48K`** (`54,442` tok) | `~2,077 t/s` | `9,193.7 t/s` | `10,155.1 t/s` | `10,182.6 t/s` | **`10,277.0 t/s` (`5.297 s`)** | **`+11.8%`** | `bench_glm53.py` (run 1/2) |
| **Cold Prefill `405K`** (HiSparse Canary) | — | — | N/A | `8,592 t/s` (`47.18s`) | **`8,679 t/s` (`46.68 s` peak; `8,442` warm)** | — | `test_hisparse_real_spill_7f.py` |
| **1u `struct`** (JSON, `400` tok) | `158–161 t/s` | `213.3 t/s` | `451.2 t/s` | `450.6 t/s` | **`460.9 t/s` (`461.4` peak)** | **`2.16×`** | Zero-spill W8A16 + calibrated `k` |
| **1u `code`** (Python, `400` tok) | `96–100 t/s` | `108.8 t/s` | `348.0 t/s` | `357.1 t/s` | **`356.5 t/s` (`356.9` peak, `ttft=109ms`)** | **`3.28×`** | `bench_glm53.py` |
| **1u `prose`** (ZH, `400` tok) | `40–42 t/s` | `63.4 t/s` | `165.3 t/s` | `155.0 t/s` | **`184.4 t/s` (`+18.9%` vs Exp 12)** | **`2.91×`** | `-1.24 ms/step` intercept drop |
| **1u Long-Gen `1500` tok** | — | — | — | `182.9 t/s` (`8.20s`) | **`212.5 t/s` (`7.06 s`, `+16.2%`)** | — | `verify_m4_gates.py` (`max_rep=1`) |
| **`C=8 mixed`** (`3s+3c+2p`, `8×400`) | `241–256 t/s` | `366.5 t/s` | `667.5 t/s` | `661.9 t/s` | **`688.5 t/s` (`4.65 s` wall)** | **`1.88×`** | `bench_glm53.py` |
| **`C=32 mixed`** (`32×400`, `MAX_SEQS=32`) | — | — | `1,189.0 t/s` | `1,204.1 t/s` | **`1,239.1 t/s` (`10.33 s` wall)** | — | `32` concurrent mixed streams |
| **`C=32 struct`** (`32×400`, `MAX_SEQS=32`) | — | — | `1,462.9 t/s` | `1,425.0 t/s` | **`1,503.3` (40-rec) / `1,943.8 t/s` (JSON)** | — | `MAX_SEQS=32` RecoverSSM/KDA |
| **DFlash2 Acceptance** | — | — | — | `0.538` (`2.919`) | **`0.548` (`mean_accept_len = 2.932`)** | — | Higher than BF16 baseline |
| **4×405K Host-Only Spill Recall** | — | — | N/A | `11.05 s` (`4/4`) | **`12.09–14.85 s` (`4/4`, `3.61 GiB` H2D, `96.3%` hit)** | — | 7-Filler real eviction (`0` Xids) |
| **Quality, Parity & KDA Prefix** | `6/6` | — | `4/4` | `4/4` + `3/3` | **M4 `4/4` · L2 `3/3` · 50K Needle · `20.7×` 48K Ckpt** | — | `0` errors / `0` OOM / `0` Xids |

### 2. Optimization Progression & `230 W` Thermodynamic Roofline

At `230.00 W × 4`, a `54.4K`-token cold prefill consumes **`~1,200 Joules/GPU` (`22.0 mJ/token`)** with GPU 2/3 dynamically clamped to `870–975 MHz` at the package power wall. Breaking `10,000 tok/s` required cutting wasted Joules per token (W8A8 prefill, `mHC V2`, `kda_onorm_sig_int8`, compact indexer exchange, DFlash2 SW skip) while overlapping cross-socket collectives behind compute (`TBO v3` + `HierNv12 v6`):

| Milestone | Key Engineering Additions | `24K` / `48K` Prefill | `1u` (`struct / code / prose`) | Active / Host KV |
|---|---|---:|---:|---:|
| **Exp 8** | `HierNv12 v5` (`st.release.sys` `21 µs`), `128`-SM `thin_gemm`, parallel-CTA `mHC+cvec`, `MAX_SEQS=32` | `6,373` / `6,380` | `440.3 / 344.2 / 161.1` | `2.02M` GPU |
| **Exp 9a–9o** | `pcie_aspm=off` (`4× x16`), TBO v3, Prefill W8A8, `HierNv12 v6` INT8 AR, `mHC V2`, `kda_onorm_sig_int8`, Triton KDA ckpt | `10,285` / `10,189` | `451.1 / 348.0 / 165.3` | `2.02M` GPU |
| **Exp 10** | HiSparse HMA (`80 GiB` host) + Bugs A/B/C fixed (`index_group`, `mla_attention`, `gpu_v2_model_runner`) | `9,472` / `9,338` | `397.0 / 337.6 / 154.1` | `6.11M` active |
| **Exp 11 A+B** | `eager_host_mirror=false` + `1/4` D2H + `block_size=2304` + `hisparse_resolve_v2` (`7.4×`, `K=7`) + `MultiGroupKDA` (`68→4`) | `10,207` / `10,203` | `450.5 / 346.9 / 164.4` | `9.36M` / `11.44M` |
| **Exp 12** | Dual-socket NUMA `mpol=interleave` (`50/50`) + `200 GiB` Host + Ring-Disjoint 4-way pin (`48.2 s`) + calibrated `adaptive_k` | `10,328` / `10,183` | `450.6 / 357.1 / 155.0` | `9.89M` / `19.06M` |
| **Exp 13 (Prod)** | Zero-Spill SM80 Decode W8A16 (`w8a16_sm80_ops.py`) + `4.06 GiB/GPU` BF16 reclaim + Exp 13 calibrated `adaptive_k` | **`10,350` / `10,277`** | **`460.9 / 356.5 / 184.4`** | **`11.23M` / `19.06M`** |

> [!TIP]
> **Deep-Dive Guides**: Read the complete Exp 4 → Exp 13 engineering timeline in [docs/OPTIMIZATION.md](docs/OPTIMIZATION.md), the panoramic `sm_80` kernel & register guide in [docs/OPERATOR_OPTIMIZATION_GUIDE.md](docs/OPERATOR_OPTIMIZATION_GUIDE.md), and the flashless NVLink unlock guide in [docs/NVLINK_UNLOCK.md](docs/NVLINK_UNLOCK.md).

---

## Architecture & Distributed Pipeline

<p align="center">
  <img src="assets/glm53/architecture.svg" alt="4x CMP 170HX Dual-NV12 TP=4 + HiSparse Architecture" width="100%"/>
</p>

### Token-Wise Ping-Pong TBO v3 + `HierNv12 v6` Prefill Pipeline (Per Layer, `M = 9,216`)

```mermaid
sequenceDiagram
    autonumber
    participant Comp as "Compute Stream (s_comp · All 4 Ranks)"
    participant NV12 as "Intra-Island NV12 (GPU 0<->1, 2<->3 · 425 GB/s)"
    participant SHM as "Cross-Socket HostSHM (50/50 PCIe Gen3 x16)"

    Note over Comp,SHM: Split 9,216-tok chunk into MB0 [0..4607] & MB1 [4608..9215] with zero-copy mHC V2 state
    Comp->>Comp: MB0 Attention (W8A8 q/kda_in + causal KDA / full Sparse MLA + kda_onorm_sig_int8 + o_proj)
    Comp->>NV12: Async HierNv12 v6 Attn AR(MB0): NV12 Reduce-Scatter + Block-64 INT8 Quant (19 MiB)
    activate SHM
    NV12->>SHM: Cross-socket 50/50 HostSHM exchange (overlapped behind MB1 Attention!)
    Comp->>Comp: MB1 Attention runs concurrently on s_comp (hides cross-socket hop)
    SHM->>NV12: NV12 Dequant + All-Gather -> MB0 Attn exact rank_bit_diff=0
    deactivate SHM

    Comp->>NV12: Async HierNv12 v6 Attn AR(MB1) overlapped with MB0 mHC V2 + Marlin MoE (compiled fast-dequant)
    Comp->>NV12: Async HierNv12 v6 MoE AR(MB0) overlapped with MB1 mHC V2 + Marlin MoE
    Comp->>NV12: Async HierNv12 v6 MoE AR(MB1) overlapped with next-layer MB0 mHC V2 pre-norm
```

<details>
<summary><b>Zero-Spill <code>sm_80</code> <code>ptxas -v</code> Audit (<code>0</code> Spill Across All Custom Kernels) &amp; 34-Overlay Verification</b></summary>

1. **`overlays/w8a16_sm80_ops.py` (`-O3 -gencode=arch=compute_80,code=sm_80 -Xptxas -v`)**: **16/16 compiled kernels** (`w8a16_gemv_kernel`, `w8a16_mma_kw_kernel` with PTX `__threadfence()` on `SPLIT_K > 1`, `w8a8_mma_kw_kernel`, `fast_row_quant_s8_kernel`) report **`0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads`** (`25–32` regs GEMV, `63–79` regs W8A16 MMA, `74–90` regs W8A8 MMA, `29` regs row quant). Verified via [`benchmarks/test_w8a16_sm80_l1.py`](benchmarks/test_w8a16_sm80_l1.py) across all 10 quantized shapes, `M ∈ [0..512]`, `VLLM_THIN_GEMM`/`VLLM_BATCH_INVARIANT` guards, `workspace_lane(0/1)` isolation, 50× `SPLIT_K=4` fence stress, and bitwise CUDA-Graph capture/replay.
2. **`overlays/hisparse_fast_ops.py` (`hisparse_resolve_residency_v2`)**: **`0` compiler warnings, `46` registers, `0` spill stores, `0` spill loads**; cuts 11-layer FULL CG residency check from `0.539 ms → 0.073 ms` (`7.4×`) and unlocks `DFlash2 K=7` via `<=4`-row chunked Host LRU (`110.8 KiB <= 163 KiB` SMEM). Verified bit-exact via [`benchmarks/test_hisparse_v2_l1.py`](benchmarks/test_hisparse_v2_l1.py).
3. **`overlays/recover.py` (`_MultiGroupKDACommitter`)**: Collapses 17-group `RecoverSSM` commits from `68 → 4` Triton launches/step (`12.6×` faster under `KDA_FOLD=1`). Verified bit-exact via [`benchmarks/test_multigroup_kda_l1.py`](benchmarks/test_multigroup_kda_l1.py).
4. **34-Overlay Integrity**: Every production overlay in [`overlays/`](overlays/) is checksummed in [`overlays/SHA256SUMS`](overlays/SHA256SUMS) and verified automatically by [`ops/check-prereqs.sh`](ops/check-prereqs.sh).

</details>

---

## Quickstart

### 1. Hardware, Flashless NVLink Unlock & `pcie_aspm=off`

1. **Hardware Requirements**:
   - **4× NVIDIA CMP 170HX** (`sm_80`, unlocked to `80 GiB` HBM2e via `cmpunlocker` + open kernel module `615.71.09`, `230 W` cap).
   - **6× NVIDIA P3651 2-slot NVLink bridges** (`3` bridges on `GPU 0↔1`, `3` bridges on `GPU 2↔3` → Dual `NV12`).
   - **Host RAM**: `>= 256 GiB` recommended for the full `200 GiB` NUMA-interleaved HiSparse host KV pool (`19.06M` tokens). On `192 GiB` hosts, set `host_pool_gib: 120` and `SHM_SIZE=144g` in `.env` (`9.36M` active / `11.44M` host KV).
   - **Docker** + **NVIDIA Container Toolkit**.

2. **Unlock NVLink 3.0 Without Flashing VBIOS** (full walkthrough & U11 slot-directionality pitfall in [docs/NVLINK_UNLOCK.md](docs/NVLINK_UNLOCK.md)):
   - Apply [`patches/cmp170hx-nvlink-vbios-override.patch`](patches/cmp170hx-nvlink-vbios-override.patch) on top of your `cmpunlocker` / NVIDIA open kernel module (`615.71.09`) build, install `nvidia.ko`, and run `sudo depmod -a`.
   - **Critical Hardware Tip (P3651 3.3 V Directionality)**: If you have mixed U11-shorted and unmodified cards, place the **U11-shorted card on the power-supply side of each P3651 pair** (`SLOT4` / `SLOT8` on dual-socket boards) — otherwise `MINION INITPLL` times out with `0x76 NV_ERR_NVLINK_CLOCK_ERROR`.
   - Add **`pcie_aspm=off`** to `GRUB_CMDLINE_LINUX_DEFAULT`, run `sudo update-grub`, and reboot so all 4 GPUs negotiate **`PCIe Gen3 x16`** symmetrically.
   - Verify `nvidia-smi nvlink -s` shows **48/48 links @ `25 GB/s`** and `nvidia-smi topo -m` shows **`NV12`** on `(0↔1)` and `(2↔3)`.

### 2. Clone Base Recipe, Download Weights & Apply the 34 Overlays

This repo applies cleanly on top of [`Morrowmake/glm53-flash-cmp170hx-recipe`](https://github.com/Morrowmake/glm53-flash-cmp170hx-recipe) (pinned base image `ghcr.io/morrowmake/vllm-cmp170hx@sha256:18a2f26207568128e1d792ce923e86a74e40def1e43e492db83132cab8cdbe14`):

```bash
# 1. Clone both repos
git clone https://github.com/Morrowmake/glm53-flash-cmp170hx-recipe.git
git clone https://github.com/kaka86mm/glm53-tp4-nvlink-170hx.git

# 2. Pull the pinned vllm-cmp170hx container image & model weights (~170 GB)
cd glm53-flash-cmp170hx-recipe
./start.sh install
./start.sh download
# Downloads:
#   canada-quant/GLM-5.3-Flash-W4A16-MTP  -> models/GLM-5.3-Flash-W4A16-MTP
#   incoai/GLM-5.3-Flash-DFlash2          -> models/GLM-5.3-Flash-DFlash2

# 3. Wire all 34 Exp 13 overlays + NUMA-interleaved /dev/shm + Exp 13 .env
cd ../glm53-tp4-nvlink-170hx
./ops/apply-to-recipe.sh ../glm53-flash-cmp170hx-recipe --install-env
# Optional: pass `--cvec /path/to/cvec.safetensors` if using refusal-direction steering vectors.

# 4. Edit API_KEY (and HOST=0.0.0.0 if exposing on LAN) in ../glm53-flash-cmp170hx-recipe/.env
$EDITOR ../glm53-flash-cmp170hx-recipe/.env
```

### 3. Preflight Doctor & Launch

```bash
# Verify 4x CMP 170HX, 48/48 NVLink @ 25 GB/s (0 Recovery Err), 4x PCIe x16,
# pcie_aspm=off, host RAM/NUMA, Docker runtime, and all 34 overlay SHA-256 hashes:
./ops/check-prereqs.sh --recipe-dir ../glm53-flash-cmp170hx-recipe

# Launch detached container (expect ~400 s boot including 200 GiB Ring-Disjoint pin
# and persistent Torch/Triton/SM80 extension compilation under cache/)
cd ../glm53-flash-cmp170hx-recipe
./start.sh restart
./start.sh smoke
```

Expected healthy startup log highlights:
- `GPU + host KV cache size: 11,234,881 tokens (21.43x concurrency for 524,288)`
- `200 GiB` shared host pool pinned in `~48 s` (`Node 0 Shmem ≈ 100.3 GiB` / `Node 1 Shmem ≈ 100.3 GiB`)
- `[boot-check] PASS: OK; drafts=97 proposed=670 accepted=670`

### 4. Verify & Benchmark

All API scripts use Python 3.10+ stdlib only and read `API_BASE` (default `http://127.0.0.1:8000`) and `API_KEY` from the environment:

```bash
export API_BASE=http://127.0.0.1:8000
export API_KEY="<your-api-key-from-.env>"

# 1. Full 1u (struct/code/prose) + C=8 mixed + 24K/48K cold prefill + DFlash + NVLink telemetry
python3 benchmarks/bench_glm53.py --label exp13 --out bench_exp13.json

# 2. M4 4/4 quality gates (q_9_9, q_408, 25K needle, 1500-tok no-loop) + L2 3/3 greedy determinism
python3 benchmarks/verify_m4_gates.py --out m4_gates.json

# 3. 50K cold unique-nonce needle verification
python3 benchmarks/test_needle_50k.py

# 4. Triton KDA checkpoint prefix cache exactness (24K & 48K)
python3 benchmarks/verify_kda_ckpt_prefix_cache.py

# 5. Real HiSparse GPU->Host eviction + 4x405K concurrent H2D recall stress (7 Fillers)
python3 benchmarks/test_hisparse_real_spill_7f.py
```

Optional CUDA P2P & L1 kernel unit tests:
```bash
# Dual-island NV12 P2P bandwidth & byte-level verification (run when server is stopped)
nvcc -O3 -arch=sm_80 benchmarks/nvlink_p2p_bench_pair.cu -o nvlink_p2p_bench_pair
CUDA_DEVICE_ORDER=PCI_BUS_ID ./nvlink_p2p_bench_pair

# Zero-spill SM80 W8A16, HiSparse v2, and MultiGroupKDA L1 unit tests (run against 1 idle GPU)
IMAGE="ghcr.io/morrowmake/vllm-cmp170hx@sha256:18a2f26207568128e1d792ce923e86a74e40def1e43e492db83132cab8cdbe14"
for t in test_w8a16_sm80_l1.py test_hisparse_v2_l1.py test_multigroup_kda_l1.py; do
  docker run --rm --gpus '"device=0"' -v "$PWD:/repo:ro" -v "$PWD/../glm53-flash-cmp170hx-recipe/cache:/cache" \
    --entrypoint /opt/venv/bin/python "$IMAGE" "/repo/benchmarks/$t"
done
```

### 5. LiteLLM Gateway Integration

```yaml
model_list:
  - model_name: glm-5.3-flash
    litellm_params:
      model: openai/glm-5.3-flash
      api_base: http://<server-ip>:8000/v1
      api_key: os.environ/GLM53_API_KEY
      request_timeout: 3600
      stream_timeout: 3600
    model_info:
      max_input_tokens: 524288
      max_output_tokens: 65536
      supports_vision: true
      supports_function_calling: true
      supports_reasoning: true
```

---

## Runtime Environment Switches & Repository Map

<details>
<summary><b>Key Environment Switches (<code>.env</code>) &amp; Directory Layout</b></summary>

Every major optimization has a clean one-variable kill switch in `.env` (restart with `./start.sh restart`, no rebuild required):

| Variable | Default (`ops/env.example`) | Effect |
|---|---|---|
| `GLM5_DECODE_W8A16` / `_LM_HEAD` / `_DFLASH` / `_RECLAIM_BF16` | `1 / 1 / 1 / 1` | Exp 13 zero-spill SM80 decode INT8 dense + `4.06 GiB/GPU` BF16 reclamation (`0` reverts to exact BF16 decode) |
| `GLM5_PREFILL_TBO` / `GLM5_PREFILL_W8A8` / `_INDEXER_WQB` | `1 / 1 / 1` | Exp 9 TBO v3 microbatch overlap + prefill-only CUTLASS W8A8 dense projections |
| `GLM5_TBO_ATTN_AR_INT8` / `_MOE_M1_AR_INT8` / `_MOE_M0_AR_INT8` | `1 / 1 / 1` | `HierNv12 v6` block-wise INT8 prefill cross-socket AllReduce (`<=1 MiB` decode always stays BF16) |
| `GLM5_COMPACT_INDEXER_EXCHANGE` / `GLM5_TRITON_KDA_CHECKPOINT` | `1 / 1` | Compact `int16` indexer AllGather (`8×` smaller) + fused Triton KDA prefill checkpoint export |
| `GLM5_PREFILL_SKIP_OUTSIDE_DFLASH_SW` / `_TRIM_DFLASH_SW` | `1 / 1` | Skip intermediate DFlash2 prefill outside its `2048`-token sliding window & trim final chunk |
| `VLLM_HOST_ALLREDUCE` / `VLLM_HIER_AR_SPLIT_PCT` / `VLLM_HIER_AG_MAX_SIZE` | `1 / 50 / 12582912` | Dual-NV12 `HierNv12 v6` AllReduce & full-duplex AllGather (`50` requires symmetric `4× PCIe x16`) |
| `GLM5_CVEC` / `GLM5_CVEC_SCALE` | unset / `1.0` | Optional fused `sm_80` steering-vector projection on mHC streams (no-op when unset) |

```text
.
├── README.md                                 # English overview, Exp 13 benchmarks & quickstart
├── README.zh-CN.md                           # 简体中文总览、实测数据与快速上手
├── CHANGELOG.md                              # v0.1.0 release notes (Exp 4 -> Exp 13)
├── LICENSE                                   # Apache License 2.0
├── NOTICE                                    # Upstream attributions (vLLM, Morrowmake, canoziia, NVIDIA)
├── assets/glm53/                             # Dark-theme SVG hero banner, EN/ZH charts & topology diagram
├── patches/
│   └── cmp170hx-nvlink-vbios-override.patch  # Flashless GSP vbiosOverrideArgs NVLink 3.0 unlock (MIT/GPLv2)
├── overlays/                                 # 34 verified read-only production overlays + SHA256SUMS
│   ├── w8a16_sm80_ops.py                     # Exp 13 zero-spill SM80 decode INT8 + BF16 reclaim
│   ├── hisparse_fast_ops.py                  # Exp 11 zero-spill SM80 residency v2 (46 regs, 7.4x, K=7)
│   ├── host_shm_all_reduce.py                # HierNv12 v5/v6 single-fence AR + INT8 prefill AR + AG
│   ├── model.py                              # TBO v3 + mHC V2 + kda_onorm_sig_int8 + shared INT8
│   ├── recover.py / recoverssm.py / sm80_kda.py # 17-group MultiGroupKDACommitter (68->4) + 1x metadata
│   ├── hisparse_{runtime,worker,layout,binding}.py # Ring-Disjoint pin, 1/4 D2H, block_size=2304
│   └── ... (34 files total, verified by overlays/SHA256SUMS)
├── ops/
│   ├── apply-to-recipe.sh                    # Idempotent overlay + NUMA tmpfs installer for base recipe
│   ├── check-prereqs.sh                      # Hardware, NVLink 48/48, PCIe x16, NUMA & SHA-256 doctor
│   └── env.example                           # Sanitized Exp 13 production .env template
├── benchmarks/
│   ├── bench_glm53.py                        # 1u struct/code/prose + C=8 + 24K/48K prefill + telemetry
│   ├── verify_m4_gates.py                    # M4 4/4 quality + L2 3/3 bit-exact greedy determinism
│   ├── test_needle_50k.py                    # 50K cold unique-nonce needle verification
│   ├── verify_kda_ckpt_prefix_cache.py       # 24K & 48K KDA checkpoint prefix cache exactness
│   ├── test_hisparse_real_spill_7f.py        # 7-Filler real GPU->Host spill + 4x405K H2D stress
│   ├── test_{w8a16_sm80,hisparse_v2,multigroup_kda}_l1.py # L1 kernel unit & zero-spill tests
│   └── nvlink_{p2p_bench_pair,stress_atomic}.cu # Dual-NV12 851 GB/s P2P & atomic stress benchmarks
└── docs/
    ├── OPTIMIZATION.md / .zh-CN.md           # Exp 4 -> Exp 13 full timeline, rooflines & bug root-causes
    ├── OPERATOR_OPTIMIZATION_GUIDE.md / .zh-CN.md # Panoramic sm_80 CUDA/Triton/Gluon kernel guide
    └── NVLINK_UNLOCK.md / .zh-CN.md          # CMP 170HX flashless NVLink unlock & U11 pitfall guide
```

</details>

---

## Related Projects & Attribution

- **Base Container & Launch Recipe**: [`Morrowmake/glm53-flash-cmp170hx-recipe`](https://github.com/Morrowmake/glm53-flash-cmp170hx-recipe) & `ghcr.io/morrowmake/vllm-cmp170hx` (vLLM `sm_80` foundation).
- **HiSparse / SM80 Inspiration**: [`canoziia/vllm-sm80`](https://github.com/canoziia/vllm-sm80) — inspired the Exp 11 `eager_host_mirror`, residency, and multi-group RecoverSSM optimizations adapted here for Dual-NV12 TP=4.
- **Predecessor PP=4 EXL3 Repo (No NVLink)**: [`kaka86mm/glm53-flash-170hx`](https://github.com/kaka86mm/glm53-flash-170hx) — earlier 4× CMP 170HX deployment over PCIe Gen2 x4 (`PP=4`, EXL3 4bpw, `2,077 tok/s` prefill, `~4.5M` KV).
- **Sibling Inference Repos**: [`kaka86mm/gufo-tp2-hy4-flash`](https://github.com/kaka86mm/gufo-tp2-hy4-flash), [`kaka86mm/dsv41-flash-pp4-170hx`](https://github.com/kaka86mm/dsv41-flash-pp4-170hx), [`kaka86mm/vllm-mimo-170hx`](https://github.com/kaka86mm/vllm-mimo-170hx).
- **Model Weights**: [`canada-quant/GLM-5.3-Flash-W4A16-MTP`](https://huggingface.co/canada-quant/GLM-5.3-Flash-W4A16-MTP) and [`incoai/GLM-5.3-Flash-DFlash2`](https://huggingface.co/incoai/GLM-5.3-Flash-DFlash2).

## License

All overlays, `sm_80` kernels, deployment scripts, and benchmarks in this repository are released under the **[Apache License 2.0](LICENSE)** (see [`NOTICE`](NOTICE) for full upstream attribution). [`patches/cmp170hx-nvlink-vbios-override.patch`](patches/cmp170hx-nvlink-vbios-override.patch) is dual-licensed **MIT/GPLv2** to match NVIDIA's `open-gpu-kernel-modules`. Model weights retain their original licenses.
