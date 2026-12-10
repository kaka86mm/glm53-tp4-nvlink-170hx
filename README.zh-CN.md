<p align="center">
  <img src="assets/glm53/hero-banner.svg" alt="glm53-tp4-nvlink-170hx — 4× CMP 170HX 双 NV12 TP=4 生产推理栈" width="100%"/>
</p>

<p align="center">
  <a href="README.md"><strong>English</strong></a> · <strong>简体中文</strong>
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
  面向 <b>4× NVIDIA CMP 170HX</b>（严格维持 <b>230 W 功耗上限</b>）的 <b>GLM-5.3-Flash</b>（<code>320B MoE · W4A16 + DFlash2 k=7 · 524K 上下文 · 16×4MP 视觉</code>）<b>双 NV12 TP=4</b> 生产推理栈、零寄存器溢出 <code>sm_80</code> CUDA/Triton/Gluon 算子套件与免刷 VBIOS NVLink 解锁方案。<br/>
  以 34 个只读叠加层挂载于 <a href="https://github.com/Morrowmake/glm53-flash-cmp170hx-recipe">Morrowmake/glm53-flash-cmp170hx-recipe</a>（锁定 <code>vllm-cmp170hx</code> 镜像）之上，实现 <b>11.23M 活跃 / 19.06M 宿主 BF16 KV 池</b>（<code>21.43× / 36.4× @ 524K</code>）、<b>10,350 tok/s</b> 冷预填、<b>460.9 / 356.5 / 184.4 tok/s</b> 单流解码及 <b>1,944 tok/s</b>（<code>C=32</code>）高并发吞吐。
</p>

---

## 为什么做 4× CMP 170HX 双 NV12 与本仓库价值

- **免刷 VBIOS 打通 CMP 170HX NVLink 3.0（`48/48` 链路 @ `25 GB/s`，双岛聚合 `851 GB/s` P2P）**：CMP 170HX 的硬件熔丝（`OPT_NVLINK_DISABLE=0`）与 3 个 `IOCTRL` 均完好，仅 VBIOS BIT `'I'` 表中 12 条链路的 `nvLinkparam0` bit 0 置 1 屏蔽了链路训练。开源驱动补丁 [`patches/cmp170hx-nvlink-vbios-override.patch`](patches/cmp170hx-nvlink-vbios-override.patch) 利用官方签名 GSP-RM 原生 `vbiosOverrideArgs` 系统内存通路在加载期动态清零这 12 个 bit，**不刷 SPI Flash、零变砖风险**，一次性起满双 `NV12`（`GPU 0↔1`、`GPU 2↔3`，双向并发 `425.4 + 425.8 = 851 GB/s`，0 恢复误码）；配合内核参数 `pcie_aspm=off` 恢复 4 卡对称 `PCIe Gen3 x16`，跨路集合通信实现 `50/50` 负载均衡。
- **在 `230 W` 功耗墙热力学屋顶线上突破 `10,350 tok/s` 冷预填（`Exp 9a–9o → Exp 13`）**：构建 Token 级乒乓双微批 **TBO v3**（`MB0/MB1` 各 `4608` token，将每层 4 次半片 AllReduce 完整隐藏于 KDA 因果切分、完整稀疏 MLA 切分与 Marlin MoE 计算之后）、**`HierNv12 v6`**（NV12 岛内单栅栏 `st.release.sys` + 跨 Socket 块级 INT8 压缩）、预填专用 CUTLASS `sm_80` W8A8 稠密投影、**`mHC V2`**（`1.39×`，单次功耗 `-17.5%`）、融合 **`kda_onorm_sig_int8_16x128`**（`10.5×`）、Triton 融合 KDA 检查点导出（48K 前缀命中提速 `20.7×`）、紧凑 `int16` 索引交换（AllGather 流量减 `8×`）与 128-SM KDA `fwd_h` + 编译态 Marlin 快速反量化 —— 冷预填实测 **`10,350.1 tok/s`**（`24K`）、**`10,277.0 tok/s`**（`48K`）与 **`8,679 tok/s`**（`405K`）。
- **`11.23M` 活跃 / `19.06M` 宿主无损 BF16 KV 池（`21.43× / 36.4× @ 524K`）零吞吐倒退（`Exp 10–13`）**：源码级根治 3 个上游 HiSparse/vLLM 并发与 CUDA Graph 严重缺陷（短分块 `NaN`、多请求 `Xid 31`、分段图捕获崩溃）；修复 `eager_host_mirror=false` 双重 D2H 停顿并引入 4 卡 `1/4` 并行落盘；打造零溢出 `sm_80` **`hisparse_resolve_residency_v2`**（`46` 寄存器、0 溢出、快 `7.4×`，以 `<=4` 行分块 Host LRU 重新解锁 `DFlash2 K=7`）；融合 17 组 **`MultiGroupKDACommitter`**（`68 → 4` 次 Triton 启动，提速 `12.6×`）；通过 `/dev/shm` `mpol=interleave` 将 **`200 GiB` 宿主共享锁页池** 精确 50/50 分布于双路 NUMA（Node 0 `100.34 GiB` / Node 1 `100.33 GiB`），配合 4 阶段 **Ring-Disjoint 并行 `cudaHostRegister`**（`48.2 s` 完成锁页）。
- **零溢出 SM80 解码稠密 W8A16 + 统一 BF16 权重回收（`Exp 13 加固生产版`）**：对全模型 327 个稠密权重做 TP=4 逐片离群值审计，将 `170` 个权重按 1:1 行主序 `[N, K]` INT8 量化（严格保留 Layer 44 仅有的 `3` 个离群权重为 BF16），预填与解码共享同一份 INT8 权重，回收 `129` 份重复 BF16 权重（**每卡释放 `4,062.8 MiB` 显存 → 额外扩充 `+1.35M` 活跃 KV**），并自研 4 内核零溢出 `sm_80` 扩展（**`16/16` 内核 `-Xptxas -v` 零栈帧/零溢出**，`SPLIT_K > 1` 显式加 PTX `__threadfence()`）—— 将单流实测步长截距降低 **`-1.24 ms/step`**（`8.27 → 7.03 ms`），`1u prose` 暴涨 **`+18.9%`**（`184.4 tok/s`）、`1500`-tok 长文提速 **`+16.2%`**（`212.5 tok/s`）、`1u struct` 达 **`460.9 tok/s`**、`C=8 mixed` 达 **`688.5 tok/s`**、`C=32` 达 **`1,239.1`（混合）/ `1,943.8`（结构化）tok/s**，且 **`DFlash2 accept_rate=0.548`** 高于 BF16 基线。

---

## 实测性能（`v0.1.0` · Exp 13 加固生产版）

<p align="center">
  <img src="assets/glm53/bench-zh.svg" alt="GLM-5.3-Flash 双 NV12 TP=4 实测性能对比" width="100%"/>
</p>

> [!NOTE]
> **测试平台与口径**：双路 Intel Xeon E5 v4（Broadwell-EP）+ **4× NVIDIA CMP 170HX**（`80 GiB` HBM2e，`122/128/128/124` SM，**严格维持 `230.00 W` 功限**，`pcie_aspm=off` 恢复 `4× PCIe Gen3 x16`）、**6× P3651 桥接器**（`48/48` NVLink @ `25 GB/s`，0 恢复误码）、`200 GiB` NUMA 交错 `/dev/shm`（`mpol=interleave`）。权重：`canada-quant/GLM-5.3-Flash-W4A16-MTP` + `incoai/GLM-5.3-Flash-DFlash2`（`num_speculative_tokens=7`、`by_load=[7,5,3]`、`524K` 上下文、`MAX_SEQS=32`、`MAX_BATCHED=9223`、`16×4MP` 视觉）。所有指标均由 [`benchmarks/bench_glm53.py`](benchmarks/bench_glm53.py) 客户端墙钟时间实测（`temperature=0`，`400` 生成 token）。

### 1. 端到端推理基准（无 NVLink PP=4 → Exp 9o → Exp 12 → Exp 13）

| 测试项 | 无 NVLink `PP=4`（EXL3 4bpw） | 无 NVLink `PP=4`（W4A16） | Exp 9o（`TP=4` 纯 GPU KV） | Exp 12（`9.89M` 活跃 / `19.06M` 宿主） | **Exp 13 生产版（`11.23M` 活跃 / `19.06M` 宿主）** | 相对 `PP=4` W4A16 | 验证脚本 / 说明 |
|---|---:|---:|---:|---:|---:|---:|---|
| **活跃 / 宿主 KV（`@ 524K`）** | `~4.5M` | `2.43M`（`262K`） | `2.02M`（`3.84×`） | `9.89M` / `19.06M` | **`11.23M`（`21.43×`）/ `19.06M`（`36.4×`）** | **`5.58×` vs Exp 9o** | 每卡回收 `4.06 GiB` BF16 |
| **24K 冷预填**（`27,238` tok） | `~2,077 t/s` | `8,492.0 t/s` | `10,285.2 t/s` | `10,328.4 t/s` | **`10,350.1 t/s`（`2.632 s`）** | **`+21.9%`** | `bench_glm53.py`（run 2） |
| **48K 冷预填**（`54,442` tok） | `~2,077 t/s` | `9,193.7 t/s` | `10,155.1 t/s` | `10,182.6 t/s` | **`10,277.0 t/s`（`5.297 s`）** | **`+11.8%`** | `bench_glm53.py`（run 1/2） |
| **405K 超长冷预填**（金丝雀） | — | — | N/A | `8,592 t/s`（`47.18s`） | **`8,679 t/s`（峰值 `46.68 s`；热机 `8,442`）** | — | `test_hisparse_real_spill_7f.py` |
| **单流 `struct`**（JSON，`400` tok） | `158–161 t/s` | `213.3 t/s` | `451.2 t/s` | `450.6 t/s` | **`460.9 t/s`（峰值 `461.4`）** | **`2.16×`** | 零溢出 W8A16 + 校准 `adaptive_k` |
| **单流 `code`**（Python，`400` tok） | `96–100 t/s` | `108.8 t/s` | `348.0 t/s` | `357.1 t/s` | **`356.5 t/s`（峰值 `356.9`，`ttft=109ms`）** | **`3.28×`** | `bench_glm53.py` |
| **单流 `prose`**（中文，`400` tok） | `40–42 t/s` | `63.4 t/s` | `165.3 t/s` | `155.0 t/s` | **`184.4 t/s`（较 Exp 12 `+18.9%`）** | **`2.91×`** | 步长截距 `-1.24 ms/step` |
| **单流长文 `1500` tok** | — | — | — | `182.9 t/s`（`8.20s`） | **`212.5 t/s`（`7.06 s`，`+16.2%`）** | — | `verify_m4_gates.py`（`max_rep=1`） |
| **`C=8` 混合并发**（`3s+3c+2p`） | `241–256 t/s` | `366.5 t/s` | `667.5 t/s` | `661.9 t/s` | **`688.5 t/s`（墙钟 `4.65 s`）** | **`1.88×`** | `bench_glm53.py` |
| **`C=32` 混合并发**（`32×400`） | — | — | `1,189.0 t/s` | `1,204.1 t/s` | **`1,239.1 t/s`（墙钟 `10.33 s`）** | — | `32` 路混合并发 |
| **`C=32` 结构化并发**（`32×400`） | — | — | `1,462.9 t/s` | `1,425.0 t/s` | **`1,503.3`（40条）/ `1,943.8 t/s`（JSON）** | — | `MAX_SEQS=32` RecoverSSM/KDA |
| **DFlash2 投机接受率** | — | — | — | `0.538`（`2.919`） | **`0.548`（`mean_accept_len = 2.932`）** | — | 高于 BF16 解码基线 |
| **4×405K 纯宿主逐出回捞** | — | — | N/A | `11.05 s`（`4/4`） | **`12.09–14.85 s`（`4/4`，`3.61 GiB` H2D，`96.3%` 命中）** | — | 7-Filler 真实逐出压测（`0` Xid） |
| **质量、一致性与 KDA 前缀缓存** | `6/6` | — | `4/4` | `4/4` + `3/3` | **M4 `4/4` · L2 `3/3` · 50K 大海捞针 · 48K `20.7×`** | — | `0` 错误 / `0` OOM / `0` Xid |

### 2. 优化演进总览与 `230 W` 功耗热力学屋顶线

在 `230.00 W × 4` 下，单次 `54.4K` 冷预填能耗约 **`1,200 焦耳/卡`（`22.0 mJ/token`）**，GPU 2/3 受封装功耗墙限制动态运行于 `870–975 MHz`。站稳 `10,000+ tok/s` 的本质是在降低单 token 焦耳能耗（预填 W8A8、`mHC V2`、`kda_onorm_sig_int8`、紧凑索引交换、跳过滑窗外 DFlash2）的同时，利用 `TBO v3` + `HierNv12 v6` 隐藏跨 Socket 通信：

| 里程碑 | 核心工程改动 | `24K` / `48K` 预填 | 单流（`struct / code / prose`） | 活跃 / 宿主 KV |
|---|---|---:|---:|---:|
| **Exp 8** | `HierNv12 v5`（`21 µs` 单栅栏）、`128`-SM `thin_gemm`、并行 CTA `mHC+cvec`、`MAX_SEQS=32` | `6,373` / `6,380` | `440.3 / 344.2 / 161.1` | `2.02M` GPU |
| **Exp 9a–9o** | `pcie_aspm=off`（`4× x16`）、TBO v3、预填 W8A8、`HierNv12 v6` INT8 AR、`mHC V2`、`kda_onorm_sig_int8`、Triton KDA 检查点 | `10,285` / `10,189` | `451.1 / 348.0 / 165.3` | `2.02M` GPU |
| **Exp 10** | HiSparse HMA（`80 GiB` 宿主）+ 根治上游 Bug A/B/C（`index_group`、`mla_attention`、`gpu_v2_model_runner`） | `9,472` / `9,338` | `397.0 / 337.6 / 154.1` | `6.11M` 活跃 |
| **Exp 11 A+B** | `eager_host_mirror=false` + `1/4` 并行 D2H + `block_size=2304` + `hisparse_resolve_v2`（`7.4×`、`K=7`）+ `MultiGroupKDA`（`68→4`） | `10,207` / `10,203` | `450.5 / 346.9 / 164.4` | `9.36M` / `11.44M` |
| **Exp 12** | 双路 NUMA `mpol=interleave`（`50/50`）+ `200 GiB` 宿主 + Ring-Disjoint 4 路并行锁页（`48.2 s`）+ 校准 `adaptive_k` | `10,328` / `10,183` | `450.6 / 357.1 / 155.0` | `9.89M` / `19.06M` |
| **Exp 13（生产）** | 零溢出 SM80 解码 W8A16（`w8a16_sm80_ops.py`）+ `4.06 GiB/卡` BF16 回收 + Exp 13 校准 `adaptive_k` | **`10,350` / `10,277`** | **`460.9 / 356.5 / 184.4`** | **`11.23M` / `19.06M`** |

> [!TIP]
> **技术深潜文档**：完整 Exp 4 → Exp 13 演进与屋顶线分析见 [docs/OPTIMIZATION.zh-CN.md](docs/OPTIMIZATION.zh-CN.md)，`sm_80` CUDA/Triton/Gluon 全景算子工程指南见 [docs/OPERATOR_OPTIMIZATION_GUIDE.zh-CN.md](docs/OPERATOR_OPTIMIZATION_GUIDE.zh-CN.md)，CMP 170HX 免刷 VBIOS NVLink 解锁与 U11 槽位踩坑实录见 [docs/NVLINK_UNLOCK.zh-CN.md](docs/NVLINK_UNLOCK.zh-CN.md)。

---

## 系统架构与分布式流水线

<p align="center">
  <img src="assets/glm53/architecture.svg" alt="4× CMP 170HX 双 NV12 TP=4 + HiSparse 系统架构" width="100%"/>
</p>

### Token 级乒乓双微批 TBO v3 + `HierNv12 v6` 预填流水线（单层，`M = 9,216`）

```mermaid
sequenceDiagram
    autonumber
    participant Comp as "计算流 (s_comp · 4 卡)"
    participant NV12 as "岛内 NV12 (GPU 0<->1, 2<->3 · 425 GB/s)"
    participant SHM as "跨路 HostSHM (50/50 PCIe Gen3 x16)"

    Note over Comp,SHM: 将 9,216-tok 块切为 MB0 [0..4607] 与 MB1 [4608..9215]，零拷贝传递 mHC V2 状态
    Comp->>Comp: MB0 注意力（W8A8 投影 + 因果 KDA / 完整稀疏 MLA + kda_onorm_sig_int8 + o_proj）
    Comp->>NV12: 异步 HierNv12 v6 Attn AR(MB0)：NV12 归约散射 + 64 块级 INT8 量化（19 MiB）
    activate SHM
    NV12->>SHM: 跨 Socket 50/50 HostSHM 交换（隐藏在 MB1 注意力计算背后）
    Comp->>Comp: MB1 注意力在 s_comp 上并行执行
    SHM->>NV12: NV12 反量化 + 广播聚合 -> MB0 跨卡位级一致 (rank_bit_diff=0)
    deactivate SHM

    Comp->>NV12: 异步 Attn AR(MB1) 与 MB0 mHC V2 + Marlin MoE 重叠
    Comp->>NV12: 异步 MoE AR(MB0) 与 MB1 mHC V2 + Marlin MoE 重叠
    Comp->>NV12: 异步 MoE AR(MB1) 与下一层 MB0 mHC V2 前置归一化重叠
```

<details>
<summary><b>零溢出 <code>sm_80</code> <code>ptxas -v</code> 审计（全部自研核函数 <code>0</code> 溢出）与 34 文件校验清单</b></summary>

1. **`overlays/w8a16_sm80_ops.py`（`-O3 -gencode=arch=compute_80,code=sm_80 -Xptxas -v`）**：**16/16 编译内核**（`w8a16_gemv_kernel`、在 `SPLIT_K > 1` 含显式 PTX `__threadfence()` 的 `w8a16_mma_kw_kernel`、`w8a8_mma_kw_kernel`、`fast_row_quant_s8_kernel`）全部满足 **`0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads`**（GEMV `25–32` 寄存器、W8A16 MMA `63–79` 寄存器、W8A8 MMA `74–90` 寄存器、行量化 `29` 寄存器），由 [`benchmarks/test_w8a16_sm80_l1.py`](benchmarks/test_w8a16_sm80_l1.py) 完成全形状、安全守卫、50× `SPLIT_K=4` 栅栏压测与逐位 CUDA Graph 捕获/重放验证。
2. **`overlays/hisparse_fast_ops.py`（`hisparse_resolve_residency_v2`）**：**`0` 编译告警、`46` 寄存器、`0` 溢出**；将 11 层 FULL CG 驻留检查从 `0.539 ms → 0.073 ms`（`7.4×`），并通过 `<=4` 行分块 Host LRU 解锁 `DFlash2 K=7`（`110.8 KiB <= 163 KiB` 共享内存），经 [`benchmarks/test_hisparse_v2_l1.py`](benchmarks/test_hisparse_v2_l1.py) 逐位验证。
3. **`overlays/recover.py`（`_MultiGroupKDACommitter`）**：将 17 组 `RecoverSSM` 提交从 `68 → 4` 次 Triton 启动/步（`KDA_FOLD=1` 提速 `12.6×`），经 [`benchmarks/test_multigroup_kda_l1.py`](benchmarks/test_multigroup_kda_l1.py) 逐位验证。
4. **34 个叠加层完整性校验**：所有生产文件均已登记于 [`overlays/SHA256SUMS`](overlays/SHA256SUMS)，[`ops/check-prereqs.sh`](ops/check-prereqs.sh) 启动前自动核验。

</details>

---

## 快速上手

### 1. 硬件、免刷 VBIOS NVLink 解锁与 `pcie_aspm=off`

1. **硬件需求**：
   - **4× NVIDIA CMP 170HX**（`sm_80`，通过 `cmpunlocker` + 开源驱动 `615.71.09` 解锁至 `80 GiB` HBM2e，`230 W` 功限）。
   - **6× NVIDIA P3651 2-slot NVLink 桥**（`GPU 0↔1` 装 3 条、`GPU 2↔3` 装 3 条 → 双 `NV12`）。
   - **主机内存**：推荐 `>= 256 GiB` 以开启完整 `200 GiB` NUMA 交错宿主 KV 池（`19.06M` token）；若主机为 `192 GiB`，将 `.env` 中 `host_pool_gib` 调整为 `120`、`SHM_SIZE=144g`（`9.36M` 活跃 / `11.44M` 宿主 KV）。
   - **Docker** + **NVIDIA Container Toolkit**。

2. **免刷 VBIOS 解锁 NVLink 3.0**（完整流程与 U11 槽位方向性避坑见 [docs/NVLINK_UNLOCK.zh-CN.md](docs/NVLINK_UNLOCK.zh-CN.md)）：
   - 将 [`patches/cmp170hx-nvlink-vbios-override.patch`](patches/cmp170hx-nvlink-vbios-override.patch) 合入 `cmpunlocker` / NVIDIA 开源驱动（`615.71.09`）编译安装并 `sudo depmod -a`。
   - **重要硬件避坑（P3651 桥 3.3 V 单侧取电）**：若 4 卡中混有 U11 短接卡与未改卡，**必须将 U11 短接卡插在每对桥接卡的供电侧槽位**（如双路主板的 `SLOT4` / `SLOT8`），否则 `MINION INITPLL` 会报 `0x76 NV_ERR_NVLINK_CLOCK_ERROR` 导致退化为 `PHB`。
   - 在 `GRUB_CMDLINE_LINUX_DEFAULT` 添加 **`pcie_aspm=off`**，`sudo update-grub` 并重启，确保 4 卡对称协商为 **`PCIe Gen3 x16`**。
   - 确认 `nvidia-smi nvlink -s` 显示 **48/48 条链路 @ `25 GB/s`** 且 `nvidia-smi topo -m` 呈现双 **`NV12`**。

### 2. 克隆基础配方、拉取权重并一键挂载 34 个叠加层

本仓库直接叠加于 [`Morrowmake/glm53-flash-cmp170hx-recipe`](https://github.com/Morrowmake/glm53-flash-cmp170hx-recipe)（锁定基础镜像 `ghcr.io/morrowmake/vllm-cmp170hx@sha256:18a2f26207568128e1d792ce923e86a74e40def1e43e492db83132cab8cdbe14`）：

```bash
# 1. 克隆基础配方与本仓库
git clone https://github.com/Morrowmake/glm53-flash-cmp170hx-recipe.git
git clone https://github.com/kaka86mm/glm53-tp4-nvlink-170hx.git

# 2. 拉取锁定镜像与模型权重（约 170 GB）
cd glm53-flash-cmp170hx-recipe
./start.sh install
./start.sh download
# 自动下载：
#   canada-quant/GLM-5.3-Flash-W4A16-MTP  -> models/GLM-5.3-Flash-W4A16-MTP
#   incoai/GLM-5.3-Flash-DFlash2          -> models/GLM-5.3-Flash-DFlash2

# 3. 幂等注入 34 个 Exp 13 叠加层、NUMA 交错 /dev/shm 与生产 .env
cd ../glm53-tp4-nvlink-170hx
./ops/apply-to-recipe.sh ../glm53-flash-cmp170hx-recipe --install-env
# 如需挂载自定义 steering vector，可附加 `--cvec /path/to/cvec.safetensors`

# 4. 修改 ../glm53-flash-cmp170hx-recipe/.env 中的 API_KEY（对外暴露前再改 HOST=0.0.0.0）
$EDITOR ../glm53-flash-cmp170hx-recipe/.env
```

### 3. 启动前体检与服务拉起

```bash
# 一键核验 4× CMP 170HX、48/48 NVLink 25 GB/s（0 恢复误码）、4× PCIe x16、
# pcie_aspm=off、主机内存/NUMA、Docker 运行时及 34 个叠加层 SHA-256：
./ops/check-prereqs.sh --recipe-dir ../glm53-flash-cmp170hx-recipe

# 启动容器（含 200 GiB Ring-Disjoint 锁页与持久化 SM80 扩展缓存，约 400 s 就绪）
cd ../glm53-flash-cmp170hx-recipe
./start.sh restart
./start.sh smoke
```

正常启动日志标志：
- `GPU + host KV cache size: 11,234,881 tokens (21.43x concurrency for 524,288)`
- `200 GiB` 共享宿主池在约 `48 s` 内完成 4 路并行锁页（Node 0 `≈ 100.3 GiB` / Node 1 `≈ 100.3 GiB`）
- `[boot-check] PASS: OK; drafts=97 proposed=670 accepted=670`

### 4. 全套基准与正确性验收

全部 API 脚本仅依赖 Python 3.10+ 标准库，通过环境变量 `API_BASE`（默认 `http://127.0.0.1:8000`）与 `API_KEY` 配置：

```bash
export API_BASE=http://127.0.0.1:8000
export API_KEY="<你在 .env 中配置的 API_KEY>"

# 1. 单流 struct/code/prose + C=8 混合 + 24K/48K 冷预填 + DFlash/NVLink/功耗遥测
python3 benchmarks/bench_glm53.py --label exp13 --out bench_exp13.json

# 2. M4 4/4 质量门（9.9 vs 9.11、17*24、25K 大海捞针、1500 tok 防复读）+ L2 3/3 贪心确定性
python3 benchmarks/verify_m4_gates.py --out m4_gates.json

# 3. 50K 冷预填唯一随机口令大海捞针
python3 benchmarks/test_needle_50k.py

# 4. Triton KDA 检查点前缀缓存精确度验证（24K & 48K）
python3 benchmarks/verify_kda_ckpt_prefix_cache.py

# 5. 7-Filler 真实 GPU->Host 逐出 + 4×405K 并发 H2D 稀疏回捞压测
python3 benchmarks/test_hisparse_real_spill_7f.py
```

可选 CUDA P2P 与 L1 算子单测（停服后或单张空闲卡上运行）：
```bash
# 双岛 NV12 P2P 带宽与逐字节压测
nvcc -O3 -arch=sm_80 benchmarks/nvlink_p2p_bench_pair.cu -o nvlink_p2p_bench_pair
CUDA_DEVICE_ORDER=PCI_BUS_ID ./nvlink_p2p_bench_pair

# 零溢出 SM80 W8A16、HiSparse v2 与 MultiGroupKDA L1 单元测试
IMAGE="ghcr.io/morrowmake/vllm-cmp170hx@sha256:18a2f26207568128e1d792ce923e86a74e40def1e43e492db83132cab8cdbe14"
for t in test_w8a16_sm80_l1.py test_hisparse_v2_l1.py test_multigroup_kda_l1.py; do
  docker run --rm --gpus '"device=0"' -v "$PWD:/repo:ro" -v "$PWD/../glm53-flash-cmp170hx-recipe/cache:/cache" \
    --entrypoint /opt/venv/bin/python "$IMAGE" "/repo/benchmarks/$t"
done
```

### 5. LiteLLM 网关接入示例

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

## 环境变量开关与仓库结构

<details>
<summary><b>关键运行开关（<code>.env</code>）与目录地图</b></summary>

每一项核心优化都保留单变量热切换开关（修改 `.env` 后 `./start.sh restart` 即可，无需重编镜像）：

| 环境变量 | 默认值（`ops/env.example`） | 作用 |
|---|---|---|
| `GLM5_DECODE_W8A16` / `_LM_HEAD` / `_DFLASH` / `_RECLAIM_BF16` | `1 / 1 / 1 / 1` | Exp 13 零溢出 SM80 解码 INT8 稠密 + 每卡回收 `4.06 GiB` BF16（设 `0` 退回纯 BF16 解码） |
| `GLM5_PREFILL_TBO` / `GLM5_PREFILL_W8A8` / `_INDEXER_WQB` | `1 / 1 / 1` | Exp 9 TBO v3 双微批重叠 + 预填专用 CUTLASS W8A8 稠密投影 |
| `GLM5_TBO_ATTN_AR_INT8` / `_MOE_M1_AR_INT8` / `_MOE_M0_AR_INT8` | `1 / 1 / 1` | `HierNv12 v6` 预填跨路块级 INT8 AllReduce（`<=1 MiB` 解码恒为 BF16） |
| `GLM5_COMPACT_INDEXER_EXCHANGE` / `GLM5_TRITON_KDA_CHECKPOINT` | `1 / 1` | 紧凑 `int16` 索引 AllGather（流量降 `8×`）+ Triton 融合 KDA 预填检查点导出 |
| `GLM5_PREFILL_SKIP_OUTSIDE_DFLASH_SW` / `_TRIM_DFLASH_SW` | `1 / 1` | 跳过滑窗（`2048`）外的中间块 DFlash2 预填并裁剪末块上下文 |
| `VLLM_HOST_ALLREDUCE` / `VLLM_HIER_AR_SPLIT_PCT` / `VLLM_HIER_AG_MAX_SIZE` | `1 / 50 / 12582912` | 双 NV12 `HierNv12 v6` AllReduce 与全双工 AllGather（`50` 需 4 卡对称 `PCIe x16`） |
| `GLM5_CVEC` / `GLM5_CVEC_SCALE` | 未设置 / `1.0` | 可选 `sm_80` 融合方向向量投影（未设置时自动无操作） |

完整目录布局见英文版 [README.md](README.md#runtime-environment-switches--repository-map)。

</details>

---

## 相关项目与致谢

- **基础容器与启动配方**：[`Morrowmake/glm53-flash-cmp170hx-recipe`](https://github.com/Morrowmake/glm53-flash-cmp170hx-recipe) 与 `ghcr.io/morrowmake/vllm-cmp170hx`。
- **HiSparse / SM80 优化参考**：[`canoziia/vllm-sm80`](https://github.com/canoziia/vllm-sm80) —— 启发了 Exp 11 的 `eager_host_mirror`、驻留核函数与多组 RecoverSSM 优化架构。
- **前代无 NVLink PP=4 EXL3 方案**：[`kaka86mm/glm53-flash-170hx`](https://github.com/kaka86mm/glm53-flash-170hx)（4× CMP 170HX PCIe Gen2 x4，`PP=4` + EXL3 4bpw，`2,077 tok/s` 预填、`~4.5M` KV）。
- **同系列开源推理仓库**：[`kaka86mm/gufo-tp2-hy4-flash`](https://github.com/kaka86mm/gufo-tp2-hy4-flash)、[`kaka86mm/dsv41-flash-pp4-170hx`](https://github.com/kaka86mm/dsv41-flash-pp4-170hx)、[`kaka86mm/vllm-mimo-170hx`](https://github.com/kaka86mm/vllm-mimo-170hx)。
- **模型权重**：[`canada-quant/GLM-5.3-Flash-W4A16-MTP`](https://huggingface.co/canada-quant/GLM-5.3-Flash-W4A16-MTP) 与 [`incoai/GLM-5.3-Flash-DFlash2`](https://huggingface.co/incoai/GLM-5.3-Flash-DFlash2)。

## 许可协议

本仓库中的叠加层代码、`sm_80` 算子、运维脚本与基准套件均采用 **[Apache License 2.0](LICENSE)** 开源（完整上游致谢见 [`NOTICE`](NOTICE)）；[`patches/cmp170hx-nvlink-vbios-override.patch`](patches/cmp170hx-nvlink-vbios-override.patch) 与 NVIDIA `open-gpu-kernel-modules` 保持一致采用 **MIT/GPLv2** 双许可。模型权重遵循原版权方协议。
