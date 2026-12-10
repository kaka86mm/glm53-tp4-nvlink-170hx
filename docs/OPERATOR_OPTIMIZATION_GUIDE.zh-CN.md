# GLM-5.3-Flash 4× CMP 170HX（`sm_80`）全景算子优化思路与内核工程指南

[English](OPERATOR_OPTIMIZATION_GUIDE.md) · **简体中文** · [优化演进全记录](OPTIMIZATION.zh-CN.md) · [NVLink 解锁指南](NVLINK_UNLOCK.zh-CN.md) · [返回首页](../README.zh-CN.md)

> **覆盖范围**：Exp 4 → Exp 13 加固生产版（`v0.1.0`，34 个叠加层）  
> **目标硬件**：4× NVIDIA CMP 170HX（`sm_80` GA100，`80 GiB` HBM2e 实测峰值 `~1,935 GB/s`，`122/128/128/124` SM，`230.00 W` 功限，6× P3651 双 NV12，`4× PCIe Gen3 x16`）  
> **核心契约**：**严格零寄存器溢出（`-Xptxas -v` 下栈帧/读写溢出全为 `0`）**、CUDA Graph 捕获/重放逐位确定、`0` NVRM Xid、Layer 44 离群权重保留 BF16，并通过 M4 `4/4` + L2 `3/3` + 50K 大海捞针 + 7-Filler HiSparse 真实逐出压测。

---

## 目录

1. [第一性原理：`sm_80` CMP 170HX 硬件律与 `230 W` 双屋顶线](#1-第一性原理sm_80-cmp-170hx-硬件律与-230-w-双屋顶线)
2. [架构思想：四区间 `M` 算子动态分派](#2-架构思想四区间-m-算子动态分派)
3. [编译纪律、零溢出 `ptxas -v` 审计与 PTX 弱序内存模型](#3-编译纪律零溢出-ptxas--v-审计与-ptx-弱序内存模型)
4. [零重排 SM80 解码稠密 W8A16 与统一 BF16 回收（`w8a16_sm80_ops.py`）](#4-零重排-sm80-解码稠密-w8a16-与统一-bf16-回收w8a16_sm80_opspy)
5. [双 NV12 分层集合通信（`HierNv12 v5/v6`、`host_shm_all_reduce.py`）](#5-双-nv12-分层集合通信hiernv12-v5v6host_shm_all_reducepy)
6. [零溢出 HiSparse 驻留解析与 `<=4` 行分块 Host LRU（`hisparse_fast_ops.py`）](#6-零溢出-hisparse-驻留解析与-4-行分块-host-lruhisparse_fast_opspy)
7. [KDA / RecoverSSM 17 组融合、128-SM `fwd_h` 与 Triton 检查点导出](#7-kda--recoverssm-17-组融合128-sm-fwd_h-与-triton-检查点导出)
8. [预填/解码 `mHC V2`、`kda_onorm_sig_int8`、稀疏索引与编译态 Marlin MoE](#8-预填解码-mhc-v2kda_onorm_sig_int8稀疏索引与编译态-marlin-moe)
9. [反直觉负结果清单与三层精度门禁](#9-反直觉负结果清单与三层精度门禁)
10. [34 个生产叠加层全景索引](#10-34-个生产叠加层全景索引)

---

## 1. 第一性原理：`sm_80` CMP 170HX 硬件律与 `230 W` 双屋顶线

1. **122–128 SM 非对称核数与 40 MB L2 甜点**：解锁版 CMP 170HX 拥有 **`122–128` SM**（高于标准 108-SM A100）、**`40 MB` L2** 与 **`164 KiB` 可选 SMEM/SM**。为 108 SM 调优的旧表（如 `thin_gemm`、`KDA fwd_h` 64 CTA）会空置 12–16% 算力；`M_half = 4608`（`MAX_BATCHED = 9223`）恰好把双微批活跃张量装进 40 MB L2 同时把 chunk 数减半。
2. **寄存器驻留阶梯与零溢出红线**：每个 SM 拥有 `65,536` 个 32-bit 寄存器——`<= 32` 寄存器跑满 64 warp/SM（GEMV `25–32` 寄存器、行量化 `29` 寄存器），`46–80` 寄存器维持高延迟隐藏（零栅栏 MMA `63–79` 寄存器、HiSparse 驻留 `46` 寄存器）。任何本地内存溢出（`lmem`）都会直接放大 HBM2e 读写竞争，所有自研内核在 `-Xptxas -v` 下强制 **`0` 栈帧、`0` 溢出**。
3. **`230.00 W` 功耗下的双屋顶线**：解码态受 HBM2e 带宽（`~1,935 GB/s`）与集合/微核延迟制约；持续预填严格锁死在 `230 W` 能量屋顶线（`~22.0 mJ/token`），省焦耳即提速。

---

## 2. 架构思想：四区间 `M` 算子动态分派

全模型稠密层在全部 4 个批量区间**共享同一份行主序 `[N, K]` INT8 权重（零重排、零副本）**：

```mermaid
flowchart TD
    In["稠密线性层输入行数 M（共享行主序 [N, K] INT8 + [N] FP32 缩放）"] --> D1{"M == 1 ?"}
    D1 -->|"是"| R1["区间 I：512B 突发真 W8A16 GEMV<br/>w8a16_gemv_kernel (25-32 寄存器, 0 溢出)<br/>零激活量化 · lm_head 达 1,866 GB/s (1.98x)"]
    D1 -->|"否"| D2{"2 <= M <= 16 ?"}
    D2 -->|"是 (DFlash k=3..7 / C=2..4)"| R2["区间 II：零栅栏真 W8A16 MMA<br/>w8a16_mma_kw_kernel (63-79 寄存器, 0 溢出)<br/>L1 缓存 ldg_ca_u4 读 X + K 重排 mma.m16n8k16.bf16<br/>SPLIT_K>1 显式 PTX __threadfence() · 1.52-1.55x"]
    D2 -->|"否"| D3{"17 <= M <= 256 ?"}
    D3 -->|"是 (C=8..32 CUDA Graph)"| R3["区间 III：持久化行量化 + W8A8 MMA / CUTLASS<br/>fast_row_quant_s8 (29 寄存器, 3.07 us, _LANE[0] 隔离)<br/>w8a8_mma_kw (kda_o_proj M<=32) / cutlass_scaled_mm<br/>窄层 N=1024 未回收权重在 M>12 保持 BF16"]
    D3 -->|"否 (M >= 320 预填)"| R4["区间 IV：TBO v3 预填 CUTLASS W8A8<br/>model.py 直接复用 _w8a16_entry（零重复显存！）<br/>K > 512 走 scaled_int8_quant + cutlass_scaled_mm<br/>小 K 层 shared_experts.down (K=512) 保持 BF16"]
```

---

## 3. 编译纪律、零溢出 `ptxas -v` 审计与 PTX 弱序内存模型

### 3.1 自研 `sm_80` 核函数 `ptxas -v` 审计表

| 叠加层文件 | 核函数符号 | 寄存器 | 共享内存 | 栈帧 / 溢出 | 实测收益 |
|---|---|---:|---:|---:|---|
| `overlays/w8a16_sm80_ops.py` | `w8a16_gemv_kernel`（`1/2/4` 变体） | `25–32` | `0 B` | **`0 / 0 / 0`** | `-1.366 ms/step`（`1.73×`，`lm_head` `1,866 GB/s`） |
| `overlays/w8a16_sm80_ops.py` | `w8a16_mma_kw_kernel`（`SPLIT_K=1,2,4`） | `63–79` | `0–8 KiB` | **`0 / 0 / 0`** | `-1.160 ms`（`1.55×` `M=4`）、`-1.114 ms`（`1.52×` `M=8`） |
| `overlays/w8a16_sm80_ops.py` | `w8a8_mma_kw_kernel`（`M <= 32`） | `74–90` | `~12 KiB` | **`0 / 0 / 0`** | `-0.473 ms`（`1.16×` `M=32`） |
| `overlays/w8a16_sm80_ops.py` | `fast_row_quant_s8_kernel` | `29` | `1 KiB` | **`0 / 0 / 0`** | `3.07 µs` 逐行动态 INT8 量化 |
| `overlays/hisparse_fast_ops.py` | `hisparse_resolve_residency_v2` | `46` | `0`（快）/ `110.8 KiB`（宿） | **`0 / 0 / 0`** | `0.539 → 0.0728 ms`（`7.4×`），解锁 `K=7` |
| `overlays/model.py` | `kda_onorm_sig_int8_16x128` | `<= 40` | `~4 KiB` | **`0 / 0 / 0`** | `0.444 → 0.042 ms`（`10.5×`，`-164 ms/48K`） |
| `overlays/model.py` | `mhc_pre_cvec_bf16_4096` + `post_sqrsum` | `<= 64` | `~16 KiB` | **`0 / 0 / 0`** | `0.687 → 0.496 ms`（`1.39×`，`-17.5%` 功耗） |

### 3.2 关键并发与内存序加固（Review Hardening）
1. **`SPLIT_K > 1` 归约的 PTX 弱序防竞态**：`w8a16_mma_kw_kernel` 与 `w8a8_mma_kw_kernel` 在多 CTA 写入全局部分和并以 `atomicAdd(&done[tile], 1)` 通知末到 CTA 归约前，必须插入显式 **`__threadfence()`**，保证此前全局存储对末到 CTA 可见（已通过 50× `SPLIT_K=4` 压测）。
2. **工作区通道解包与安全守卫**：修复 `_current_lane()` 解包 `_LANE[0]` 以严格隔离多流持久化 CUDA Graph 工作区；补齐 `VLLM_THIN_GEMM=0`、`VLLM_BATCH_INVARIANT=1` 旁路守卫与 C++ 入口连续性/16 字节对齐校验。

---

## 4. 零重排 SM80 解码稠密 W8A16 与统一 BF16 回收（`w8a16_sm80_ops.py`）

- **为何优于 Marlin `uint8b128`**：Marlin 需要额外一份重排权重（占 `~2.2 GiB/卡`），且在 TP=4 窄形状上实测仅 `0.62–0.98×`（慢于 BF16 `thin_gemm`）。`w8a16_sm80_ops.py` 直接读取预填 CUTLASS W8A8 同一份 `[N, K] int8`（`b_col = w_i8.t()`），在 `DeviceMemoryProfiler()` 内量化 `170` 层（显式跳过 Layer 44 仅有的 `3` 个离群权重）、回收 `129` 份重复 BF16 权重（**每卡净省 `4,062.8 MiB` → `+1.35M` 活跃 KV**），并将预填私有 W8A8 缓存从 `1,798.4 MiB` 压至 `12.0 MiB`。
- **零栅栏 `w8a16_mma_kw_kernel`（`2 <= M <= 16`）**：通过 L1 缓存 `ldg_ca_u4` 直接读取小批量 `X` 行，在寄存器双缓冲预取 `W` INT8 并直接位变换解包至 `mma.m16n8k16.f32.bf16` 片段，K 主循环内 **0 次 `__syncthreads()`**，`M=8` 时 `lm_head` 达 **`1,665 GB/s`（`2.03×`）**。

---

## 5. 双 NV12 分层集合通信（`HierNv12 v5/v6`、`host_shm_all_reduce.py`）

- **三段式分层通信**：① 岛内 NV12（`0↔1`、`2↔3`，`425 GB/s`）执行 Reduce-Scatter（`pcie_aspm=off` 恢复对称 `4× Gen3 x16` 后按 `50/50` 分担）→ ② 跨 Socket HostSHM 以 SASS 验证的 `st.global.cg` + 单次 `st.release.sys` 完成交换（`32–64 KiB` 解码实测 **`20.8–21.8 µs`**）→ ③ 岛内 NV12 All-Gather 广播回各卡。
- **预填块级 INT8 压缩（`HierNv12 v6`）**：`> 1 MiB` 预填载荷在阶段 ① 融合每 64 元素对称 INT8 量化（`36 MiB BF16 → 19 MiB INT8 + fp16 scale`），阶段 ③ 同步反量化（`rank_bit_diff = 0`）；解码（`<= 1 MiB`）恒走原味 BF16。`AllGather` 阈值提至 `<= 12 MiB/卡`，支撑紧凑 `int16` 索引全双工交换。

---

## 6. 零溢出 HiSparse 驻留解析与 `<=4` 行分块 Host LRU（`hisparse_fast_ops.py`）

- **并行全驻留快路径（`46` 寄存器、`0` 溢出、`7.4×` 提速）**：引入 1-int GPU `all_resident_flag`（仅在宿主页状态变化时由 `hisparse_worker.py` 懒更新），全驻留时全部 `T` 个 CTA 并行执行、0 原子操作、0 共享内存访问，并用 3 指令 Granlund-Montgomery `FastDiv` 替代 `block_size=2304` 的 60 周期软件除法，将 11 层 FULL CG 延迟从 `0.5390 ms` 压至 **`0.0728 ms`**，且可在同一张捕获的 CUDA Graph 内无缝切换 `1 ↔ 0`。
- **`<=4` 行分块 Host LRU 解锁 `DFlash2 K=7`**：单请求 `q <= 8` 行拆为 `<=4` 行子块（共享内存由超标的 `183,076 B` 压至 `110.8 KiB <= 163 KiB`），因 `hot_size = 18,432 >= 8 × 2,176 = 17,408` 且阶段 5 保持残余 LRU 序，子块 1 绝不驱逐子块 0 的热行（3 步连续满逐出逐位通过）。

---

## 7. KDA / RecoverSSM 17 组融合、128-SM `fwd_h` 与 Triton 检查点导出

- **17 组融合 `_MultiGroupKDACommitter`（`overlays/recover.py`、`overlays/recoverssm.py`）**：将 17 组循环提交（`51` 次 + `17` 次冗余对齐后处理 = `68` 次启动/步）融合为 **4 个多组批量 Triton 核**，静态缓存 `data_ptr`（FULL CG 下零 H2D 拷贝），`KDA_FOLD=1` 下 `3.236 → 0.257 ms`（**`12.6×` 提速**，逐位一致）。
- **`17× → 1×` CPU 元数据复用（`overlays/sm80_kda.py`）**：为 `RecoverSSM` 恢复 `supports_update_block_table = True` 与 `update_block_table()`，消除每步 17 次重复 CPU 元数据构造。
- **128-SM KDA `fwd_h`（`overlays/kda_prefill.py`）**：采用 `BV=16, nw=4, ns=3` 发射 128 CTA 跑满全卡 SM（`1.30×`，`0`-ULP）。
- **Triton KDA 预填检查点（`overlays/kda_checkpoint.py`、`overlays/common_kda.py`）**：融合导出并修正 `state_len = self.conv_size - 1`（`3` 而非 `10`），48K 前缀命中提速 **`20.7×`** 且 `exact_match=True`。

---

## 8. 预填/解码 `mHC V2`、`kda_onorm_sig_int8`、稀疏索引与编译态 Marlin MoE

- **预填 `mHC V2` + `kda_onorm_sig_int8_16x128`（`overlays/model.py`）**：1 项精确 BF16 `hc_fn` + 原地 `post_sqrsum` + 2 栅栏寄存器驻留 `pre_cvec_v2`（`1.39×`、`-17.5%` 焦耳）；单 warp/head 融合 `RMSNormGated(sigmoid) + scaled_int8_quant` 提速 **`10.5×`**（`0.444 → 0.042 ms`）。
- **解码并行 CTA `mHC+cvec` Gluon（`overlays/mhc_decode.py`）**：`grid=(M, 6)` 隐藏 3 方向投影（`-0.33 ~ -0.62 ms/step`）。
- **稀疏索引与编译态 Marlin（`overlays/sparse_indexer.py`、`overlays/marlin_prefill.py`、`overlays/thin_gemm_v74.py`）**：紧凑 `int16` 索引交换（流量降 `8×`）+ 融合 `_expand_and_remap`（`4.05×`、`2080` 槽位）+ 编译态 `(64,512,1)` 快速反量化 redo（`1.23–1.31×`）+ 128-SM `thin_gemm` 134 组重调表。

---

## 9. 反直觉负结果清单与三层精度门禁

1. **Marlin `uint8b128` 解码稠密层**：实测 `0.62–0.98×` 且需额外权重副本 → 否决，改用零重排 `w8a16_sm80_ops.py`（`1.52–2.03×`）。
2. **朴素 Triton W8A16 与逐 CTA 块量化**：`M <= 16` 下仅 `0.62–1.18×` → 否决，改用零栅栏 `w8a16_mma_kw_kernel`。
3. **小 `K=512` 层（`shared_experts.down_proj`）开 W8A8**：量化开销盖过算力收益（`0.130 ms` vs BF16 `0.098 ms`）→ 保持 BF16。
4. **4 卡同时 `cudaHostRegister` 重叠物理页**：触发 `nvidia.ko err=1` → 改为 4 阶段严格不相交 **Ring-Disjoint 并行锁页**（`200 GiB` 仅 `48.2 s`，0 错误）。
5. **强行量化 Layer 44 的 3 个离群权重**：仅排除这 `28 MiB/卡` 即可把 `DFlash2 accept_rate` 保在 **`0.548`**（甚至高于 BF16 的 `0.538`）。

---

## 10. 34 个生产叠加层全景索引

完整 34 文件容器挂载映射与职责说明见英文版 [OPERATOR_OPTIMIZATION_GUIDE.md](OPERATOR_OPTIMIZATION_GUIDE.md#10-panoramic-34-overlay-source-reference-table)，校验和登记于 [`overlays/SHA256SUMS`](../overlays/SHA256SUMS)。
