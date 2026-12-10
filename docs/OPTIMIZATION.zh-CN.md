# GLM-5.3-Flash 双 NV12 TP=4 工程与优化演进全记录（`v0.1.0` · Exp 4 → Exp 13）

[English](OPTIMIZATION.md) · **简体中文** · [全景算子工程指南](OPERATOR_OPTIMIZATION_GUIDE.zh-CN.md) · [NVLink 免刷卡解锁指南](NVLINK_UNLOCK.zh-CN.md) · [返回首页](../README.zh-CN.md)

本文完整记录在 **4× NVIDIA CMP 170HX（`80 GiB` HBM2e、严格维持 `230.00 W` 功限、6× P3651 双 NV12、`4× PCIe Gen3 x16`）** 上，从 **无 NVLink PP=4 基线** 演进至 **Exp 13 加固生产栈** 的系统、集合通信、分层内存与 `sm_80` 算子工程实践。

---

## 1. 硬件物理边界与双屋顶线（`230.00 W × 4`）

### 1.1 芯片与互联拓扑
- **算力与显存**：4× GA100 衍生 NVIDIA CMP 170HX（`sm_80`，解锁至 `80 GiB` HBM2e，标称 `1,493 GB/s` / 实测峰值 `~1,935 GB/s`；实机 4 卡 SM 数 `122, 128, 128, 124`）。
- **双岛 NV12 + 对称 PCIe x16**：双路 Intel Xeon E5 v4（Broadwell-EP QPI）承载两座对称 `NV12` 岛：
  - **Socket 0 / NUMA 0**：`GPU 0 ↔ GPU 1`（3 条 P3651 桥，12 条 NVLink 3.0 @ `25 GB/s`，实测单向 `273.2 GB/s` / 双向 `425.6 GB/s`）。
  - **Socket 1 / NUMA 1**：`GPU 2 ↔ GPU 3`（3 条 P3651 桥，12 条 NVLink 3.0 @ `25 GB/s`，实测单向 `273.3 GB/s` / 双向 `425.7 GB/s`）。
  - **跨路互联**：通过 `pcie_aspm=off` 消除 `GPU 2` 被 ASPM 降速至 `x8` 的缺陷，4 卡全部恢复 `PCIe Gen3 x16`，由 `HierNv12 v5/v6` HostSHM 桥接跨 Socket 通信。
- **`230.00 W` 功耗热力学双屋顶线**：
  - **解码态（`M = 1..128`）**：受限于 HBM2e 带宽与微核启动/跨卡同步延迟（均功耗 `120–195 W`，SM 维持高加速频率）。稠密权重带宽减半（`w8a16_sm80_ops`）、集合通信压低（`HierNv12 v5` `21 µs`）与主机/内核开销削减（`hisparse_resolve_v2`、`MultiGroupKDA`、`sm80_kda`）直接线性转化为 tok/s 提升。
  - **持续冷预填（`24K–405K`）**：严格撞上 **`230.00 W` 能量屋顶线**（单次 `54.4K` 预填耗能约 `1,200 焦耳/卡` = **`22.0 mJ/token`**），128-SM 卡在满载下动态降频至 `870–975 MHz`。站稳 `10,000+ tok/s` 的核心是**削减每 token 焦耳能耗**（预填 W8A8、`mHC V2`、`kda_onorm_sig_int8`、紧凑索引交换、跳过滑窗外 DFlash2）并利用 **TBO v3** 隐藏跨路通信。

---

## 2. Exp 4 → Exp 8：从 `PP=4` 跨越至双 NV12 `TP=4` 解码屋顶线

1. **为什么 `TP=4` 全面超越 `PP=4` 与 `PP=2+TP=2`**：
   - 无 NVLink `PP=4`（`W4A16`）单层只吃 1 卡 HBM 带宽，单流被锁在 `213.3 / 108.8 / 63.4 tok/s`，`C=8` 仅 `366.5 tok/s`。
   - 打通双 `NV12` 并构建 `HierNv12` 后，`TP=4` 在 Exp 8 即将单流拉升至 `440.3 / 344.2 / 161.1 tok/s`；随后 Exp 9 将冷预填反超 `PP=4`（`8,492 / 9,194 → 10,350 / 10,277 tok/s`）。
2. **保留至今的 Exp 8 四大解码支柱**：
   - **`HierNv12 v5` 单栅栏 AR 与全双工 AG**（`overlays/host_shm_all_reduce.py`、`overlays/sm80_communicator.py`）：岛内 NV12 Reduce-Scatter + SASS 级验证 `st.global.cg` + 单次 `st.release.sys` 跨路 HostSHM（`32–64 KiB` 解码仅 **`20.8–21.8 µs`**）。
   - **并行 CTA `mHC + cvec` Gluon 融合**（`overlays/mhc_decode.py`、`overlays/model.py`）：`grid=(M, 6)` 在 Sinkhorn 背后并行完成 3 方向 BF16 舍入投影（`diff_cu = 0.0`，`-0.33 ~ -0.62 ms/step`）。
   - **122–128 SM `thin_gemm` 调度重调**（`overlays/thin_gemm_v74.py`）：按 `num_sms() >= 100` 门控启用 134 组 `_CONFIG_OVERRIDES_128SM`（`-0.15 ~ -0.39 ms/step`）。
   - **`MAX_SEQS=32` 高并发解锁**（`overlays/recover.py`、`overlays/kda_decode.py`）：将 `RecoverSSM`/`KDA_FOLD` 解锁至 32 并发。

---

## 3. Exp 9a → Exp 9o：在 `230 W` 下突破 `10,000 tok/s` 冷预填

| 阶段 | 核心改动 | `24K` (`27.2K`) | `48K` (`54.4K`) | 关键结论 |
|---|---|---:|---:|---|
| **Exp 8** | `HierNv12 v5`、`MAX_BATCHED=4615`、GPU 2 处于 `PCIe x8` | `6,373` (`4.275s`) | `6,380` (`8.534s`) | `TP=4` 起步基线 |
| **Exp 9a** | **`pcie_aspm=off`**（`4× Gen3 x16`）+ `50/50` 切分 + 编译态 Marlin `(64,512,1)` 快速反量化 | `7,057` (`3.861s`) | `7,067` (`7.705s`) | 预填立涨 `+11%`，单流 `+2.7%` |
| **Exp 9b–9d** | 无损 **TBO v1→v2**（`MB0/MB1` 因果 KDA + 切分 MLA + 零拷贝 mHC）+ `MAX_BATCHED=9223`（`M_half=4608`） | `8,005` (`3.404s`) | `8,252` (`6.599s`) | `M_half=4608` 命中 40 MB L2 甜点，chunk 数减半 |
| **Exp 9e–9f** | **TBO v3** + **预填专用 CUTLASS W8A8**（`M >= 320`）+ **`HierNv12 v6` INT8 AR**（`36 → 19 MiB`）+ 完整 `mla_full_split` | `8,729` (`3.121s`) | `8,683` (`6.270s`) | 解码保持 100% BF16；`rank_bit_diff=0` |
| **Exp 9h** | **跳过滑窗外 DFlash2**（`SKIP_OUTSIDE_DFLASH_SW=1`）+ 紧凑 `int16` 索引 AG（减 `8×`）+ `MIN_TP_SHARD_ROWS=512` | `8,573` (`3.178s`) | `9,627` (`5.656s`) | 长预填跃升 `+1,000 tok/s` |
| **Exp 9j** | **Triton KDA 检查点导出**（修 `state_len = conv_size - 1`）+ DFlash2 末块裁剪 + `indexer.wq_b` W8A8 + `MOE_M0_AR_INT8=1` | `10,143` (`2.686s`) | `10,031` (`5.428s`) | **首次双双突破 `10,000 tok/s`！** |
| **Exp 9l–9o** | 融合 `_expand_and_remap`（`4.05×`，`2080` 槽位）+ KDA `fwd_h` `BV=16/ns=3`（`1.30×`）+ **`mHC V2`**（`1.39×`，`-17.5%` 功耗）+ **`kda_onorm_sig_int8`**（`10.5×`）+ `SHARD_FIXED_COST=64` | **`10,285`** (`2.649s`) | **`10,189`** (`5.343s`) | `GPU_UTIL=0.94` 彻底消除分配器 OOM 抖动 |

### Exp 9 关键踩坑与物理实证
- **Triton KDA 检查点 `state_len` 缺陷（`overlays/common_kda.py`）**：`num_spec=7` 时 `conv_state.shape[-1]` 为 `10` 而非 `conv_size - 1 = 3`，错误导出会导致前缀缓存输出漂移；修正后 `exact_match=True` 且 48K 前缀命中提速 **`20.7×`**。
- **小 `K` 权重保持 BF16**：`shared_experts.down_proj`（`K=512`）在 `230 W` 下动态量化开销反超收益（`0.130 ms` vs BF16 `0.098 ms`），限定 `K > 512` 才走预填 W8A8。
- **`mHC V2` 权重审计**：磁盘权重实查证实 `hc_attn_fn`/`hc_ffn_fn` 本身就是精确 `BF16 [24, 16384]`，直接单次精确 BF16 GEMM 减半 cuBLAS 算力，配合原地 `post_sqrsum` 与 2 栅栏寄存器驻留 `pre_cvec_v2`，单次 48K 省 `202 ms`。

---

## 4. Exp 10：HiSparse `>5M` KV 扩容与 3 个上游严重 Bug 根治

引入 `HiSparseConnector` 将无损 BF16 KV 池从 `2.02M` 扩容至 **`6.11M`（`11.65× @ 524K`）** 时，暴露并根治了 3 个上游并发/CUDA Graph 缺陷：

1. **Bug A & Bug B（`M ∈ [257..511]` 短块偶发 `NaN` + 多请求 `Xid 31` 非法访存）— `overlays/index_group.py`**：
   - *根因*：非 TBO 急切批次调用 `leader.batch_block_table()` 在 `compute_stream` 上发射 `index_select` 位于 `logical_topk_ready` 记录之后，但 `_convert_once` 在 `side_stream` 仅等待 `logical_topk_ready`，未等待 `compute_stream` 也未调用 `record_stream`，导致 `triton_convert_req_index_to_global_index` 读到陈旧/已释放块索引。
   - *修复*：为 `_convert_once` 增加 `wait_compute_stream=True`，在非捕获路径补充 `side_stream.wait_stream(compute_stream)` 与 `block_table.record_stream(side_stream)`。
2. **Bug C（`pt ∈ [130..256]` 分段 CUDA Graph 崩溃）— `overlays/mla_attention.py`、`overlays/gpu_v2_model_runner.py`**：
   - *根因*：`VLLM_USE_BREAKABLE_CUDAGRAPH=1` 下 `unified_mla_kv_cache_update` 缺少 `@eager_break_during_capture`，且 `gpu_v2_model_runner.py` 在 `PIECEWISE/NONE` 模式调用 `kv_connector.pre_forward(...)` 时漏传 `attn_metadata`。
   - *修复*：补齐 `@eager_break_during_capture` 装饰器并透传 `attn_metadata=attn_metadata`。

---

## 5. Exp 11（参考 `canoziia/vllm-sm80` A+B 方案）：`9.36M` KV 零吞吐惩罚

Exp 10 带来了 `-7.9%` 预填与 `-12%` 单流折损（且 DFlash 退回 `K=6`）。通过 `py-spy` 与 CUDA Graph 微基准彻底消除了全部 5 项 HiSparse 额外税：

1. **修复 `eager_host_mirror=false` 双重 D2H 与 DFlash 停顿（`overlays/hisparse_runtime.py`、`overlays/hisparse_worker.py`）**：上游 `is_hisparse_decode_batch` 硬判 `max_query_len == 1`，导致所有 DFlash 投机解码（`max_query_len=7/8`）和预填均误触 `host_mirror_required=True` 与每步 `event.synchronize()` + Rank 0 `233.4 MB/chunk` 冗余落盘；改按 `runtime.eager_host_mirror` 判定后停顿清零。
2. **4 卡并行 `1/4 D2H` + `block_size=2304` + `120 GiB` 宿主池（`overlays/hisparse_{worker,binding,layout}.py`）**：按 `layer_index % 4 == tp_rank` 将 11 层封页 D2H 均摊到 4 张卡，配合 `dma_stream.synchronize() + tp_group.barrier()` 保证可见性；将块大小减半至 `2304`（`2×1152` 精确对齐）并去除 `pack_budget` 中 `2 *` 过量填充，活跃 KV 跃升至 **`9.36M`**（`17.85×`），48K KDA 前缀命中从 `8.6×` 跃升至 `21.0×`。
3. **零溢出 SM80 `hisparse_resolve_residency_v2`（`overlays/hisparse_fast_ops.py`）**：以 **`46` 寄存器、0 溢出** 自研 SM80 核函数替换原版单 CTA 串行扫描与 60 周期软件除法，GPU `all_resident_flag` 并行快路径将 11 层 FULL CG 驻留检查从 `0.5390 ms` 压至 **`0.0728 ms`（快 `7.4×`）**；并通过 **`<=4` 行分块 Host LRU**（`110.8 KiB <= 163 KiB` SMEM）重新解锁完整 **`DFlash2 K=7`（`by_load=[7,5,3]`）**。
4. **多组 Mamba CPU 元数据复用（`overlays/sm80_kda.py`）**：`block_size=2304` 产生 17 个 Mamba 组；恢复 `supports_update_block_table = True` 并实现 `update_block_table()`，将 CPU 元数据构建从 **`17× → 1×`**（每步省 `7–9 ms`）。
5. **17 组融合 `_MultiGroupKDACommitter`（`overlays/recover.py`、`overlays/recoverssm.py`）**：将 17 组循环提交与冗余对齐后处理从 **`68 → 4` 次 Triton 启动/步**（`KDA_FOLD=1` 下 `3.236 → 0.257 ms`，提速 **`12.6×`**，逐位一致）。

---

## 6. Exp 12：双路 NUMA 交错与 Ring-Disjoint 4 路并行 `200 GiB` 锁页

1. **消除 Socket 0 NUMA 倾斜（`ops/apply-to-recipe.sh`）**：监控发现 Exp 11 `99.5%`（`120.1 GiB`）宿主共享内存全部落在 Socket 0，导致 Socket 1 的 `GPU 2/3` 跨 QPI 访存；改用 `--tmpfs "/dev/shm:rw,nosuid,nodev,mode=1777,size=$SHM_SIZE,mpol=interleave"` 后精确达成 **50.00% / 50.00%** 均衡（Node 0 `100.34 GiB` / Node 1 `100.33 GiB`），405K 冷预填从 `8,279` 升至 `8,592 tok/s`（`+313 tok/s`）。
2. **`200 GiB` 宿主池（`19.06M` 宿主 KV）+ Ring-Disjoint 并行锁页（`overlays/hisparse_runtime.py`）**：采用 4 卡并行缺页填充 `populate_shard`（`54.5 s`）+ **4 阶段严格不相交 Ring-Disjoint `cudaHostRegister`**（规避多卡并发锁同一物理页触发 `nvidia.ko err=1`）：`199.98 GiB` 全 4 卡锁页仅 **`48.2 s`（提速 `3.8×`）**，总启动时间反向缩短（`436 s @ 120 GiB → 405 s @ 200 GiB`）。

---

## 7. Exp 13（加固生产版）：零溢出 SM80 解码稠密 W8A16 + `4.06 GiB/卡` BF16 回收

1. **全 45 层 TP=4 逐片 INT8 离群值审计**：扫描全部 `327` 个目标/DFlash2/`lm_head` 稠密权重，**`324/327`** 相对 L2 误差 `<1.3%`（`>= 38 dB` SNR，`lm_head` 仅 `0.917%` / `40.8 dB`）；仅 Layer 44 末层存在 `3` 个离群权重（`o_proj`、`shared_experts.up/down_proj`，共 `28 MiB/卡`），显式保留 BF16。
2. **预填/解码 1:1 共享 INT8 与重复 BF16 回收（`overlays/w8a16_sm80_ops.py`、`overlays/gpu_v2_model_runner.py`、`overlays/model.py`）**：在 `DeviceMemoryProfiler()` 内、`determine_available_memory()` 之前量化 **`170` 个稠密权重**（`2,198.0 MiB` INT8），回收 **`129` 份重复 BF16 权重**（**每卡释放 `4,062.8 MiB` 显存**），并与预填 W8A8 共享同一行主序 `[N, K]` INT8 缓冲（私有预填缓存从 `1,798.4 MiB → 12.0 MiB`），直接将活跃 GPU+Host KV 从 **`9.89M` 推升至 `11,234,881` token（`21.43× @ 524K`，净增 `+1.35M`）**。
3. **4 内核零溢出 SM80 扩展与代码审计加固**：
   - `16/16` 内核 `-Xptxas -v` 零栈帧/零溢出；`SPLIT_K > 1` 显式加 PTX `__threadfence()` 消除弱序内存竞态；修正 `_LANE[0]` 工作区隔离与 `VLLM_THIN_GEMM`/`VLLM_BATCH_INVARIANT` 守卫。
   - 实测单流步长方程由 `8.268 + 0.863·k` 降至 **`7.03 + 0.944·k`（截距直降 `-1.24 ms/step`）**；重新校准 `adaptive_k` 后创下全线历史新高（`24K 10,350`、`48K 10,277`、`405K 8,679`、`1u struct 460.9`、`1u prose 184.4 [+18.9%]`、`1500t 212.5 [+16.2%]`、`C=8 688.5`、`C=32 mixed 1,239.1 / struct 1,943.8`、`DFlash2 accept_rate=0.548`）。
