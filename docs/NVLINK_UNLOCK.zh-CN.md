# CMP 170HX 免刷 VBIOS 解锁 NVLink 3.0 与双 NV12 硬件排障指南

[English](NVLINK_UNLOCK.md) · **简体中文** · [优化演进全记录](OPTIMIZATION.zh-CN.md) · [返回首页](../README.zh-CN.md)

本文档说明如何在**不刷写 SPI VBIOS ROM** 的前提下，于 **4× NVIDIA CMP 170HX** 上打通全部 **48/48 条 NVLink 3.0 链路（`25 GB/s`、双岛聚合 `851 GB/s` P2P）**，并记录实机遇到的两处关键硬件坑（**P3651 桥 3.3 V 单侧取电方向性**与 **ASPM 导致 PCIe 降级 `x8`**）。

---

## 1. 根因实锤（硬件熔丝完好 vs VBIOS BIT `'I'` 表 12 个 bit）

1. **硬件与熔丝层均完整可用**：
   - 4 张 CMP 170HX BAR0 实读确认：
     - `OPT_NVLINK_DISABLE (0x820684) = 0x0`
     - `OPT_NVLINK_DEFECTIVE (0x82068c) = 0x0`
     - `STATUS_OPT_NVLINK (0x820db8) = 0x0`
   - PTOP（`0x22938` / `0x22940` / `0x22948`）完整暴露全部 3 个 `IOCTRL`（`0x00a00000` / `0x00a40000` / `0x00a80000`）。
   - `NV2080_CTRL_CMD_NVLINK_GET_NVLINK_CAPS (0x20803001)` 原驱动已返回 `capsTbl = 0x0000151f`（支持 NVLink 3.0），但 `discoveredLinkMask = 0x0`、`enabledLinkMask = 0x0`。
2. **CMP VBIOS 精确锁点（12 个 bit）**：
   - 读取 PROM（`0x300000`）可见 `262 KiB` VBIOS（偏移 `0x005e00`，长 `0x41a00`：基础 PCI ROM `0x6200` + 2 段 `NPDS` 扩展 ROM）。
   - 基础 ROM BIT 表（`+0x00b0`）Token `'I'`（`0x49`, `BIT_TOKEN_NVINIT_PTRS`）字段 `+0x1c`（`NvlinkConfigDataPtr = 0x5fb5`）指向完整有效的 `NVLINK_CONFIG_DATA_HEADER_20`（`02 08 01 01 07 0c 00 00`，12 条链路 × 7 字节），完整保留了 A100 50 Gbps / RXDET / SLM / TXTRAIN 参数。
   - **唯一禁用项**是每条记录第 0 字节的 bit 0：`nvLinkparam0 = 0x79`（`NV_NVLINK_VBIOS_PARAM0_LINK_DISABLE = 1`）。签名固件 `gsp_tu10x.bin`（`615.71.09`）据此生成 `vbiosDisabledLinkMask = 0xfff`，直接跳过链路发现与训练。

---

## 2. 免刷卡绕过机制（利用官方签名 GSP 原生 `vbiosOverrideArgs`）

反汇编官方签名固件 `gsp_tu10x.bin`（`615.71.09`）证实：
- GSP 启动时在读取硬件 PROM `0x300000` **之前**，会优先检查宿主传入的 `GSP_ARGUMENTS_CACHED.vbiosOverrideArgs.{pa, size}`（`+0xa8` / `+0xb0`）。
- 若已配置，GSP 直接从宿主连续未缓存物理内存 DMA 拷贝 VBIOS 镜像到 `pVbios->pImage`，仅校验标准 PCI ROM 头、BIT 结构与 8-bit 校验和，无需刷写 SPI Flash。

### 驱动补丁行为（[`patches/cmp170hx-nvlink-vbios-override.patch`](../patches/cmp170hx-nvlink-vbios-override.patch)）

仅在 `devId == 0x20C2 || devId == 0x2082` 且 `OPT_NVLINK_DISABLE == 0` 时生效：
1. 在 `kgspInitRm_IMPL` 读取 `pVbiosImg` 后，动态解析 `PCIR` → `BIT` → Token `'I'` → `NVLINK_CONFIG_DATA_HEADER_20`。
2. 为每张卡分配 `264 KiB`（`RM_ALIGN_UP(0x41a00, 4096)`）连续物理系统内存并拷贝原卡 VBIOS。
3. 将全部 12 条链路的 `nvLinkparam0` bit 0 清零（`0x79 → 0x78`），并在基础 ROM 末字节补齐校验和（`+12`，严格校验 8-bit 总和 `== 0x00`）。
4. 在 `kgspPopulateGspRmInitArgs` 填入 `pGspArgs->vbiosOverrideArgs.{pa, size}`，驱动卸载时自动释放。
5. **不刷 SPI Flash、不改任何 fuse、零变砖风险、随时回滚。**

> [!NOTE]
> **补丁叠放顺序**：`patches/cmp170hx-nvlink-vbios-override.patch` 基于 **`cmpunlocker`（`615.71.09`）** 补丁栈叠加（复用了 `cmpunlocker` 提供的 `_kgspSec2PostblTimingEnabled(pGpu)` CMP 170HX `devId 0x20C2/0x2082` 判定函数）。若需独立移植到原版未打 `cmpunlocker` 的 `open-gpu-kernel-modules` 源码树，将第 58 行替换为显式 PCI Device ID（`0x20C2` / `0x2082`）判定即可。

将补丁合入 `cmpunlocker` / NVIDIA `open-gpu-kernel-modules`（`615.71.09`）编译安装 `nvidia.ko` 并执行 `sudo depmod -a` 重启，4 卡 `dmesg` 将输出：
```text
GPU0..3: CMP_NVLINK: VBIOS override armed ... size=0x41a00 baseLen=0x6200 nvlOff=0x5fb5 cleared=12/12 csum=0x00
GPU0..3: CMP_NVLINK: pre-filter ioctrlMask=0x7 discovered=0xfff vbiosDis=0x0 initDis=0x0
GPU0..3: CMP_NVLINK: ENABLE_LINKS OK enabled=0xfff ...
```

---

## 3. 关键硬件避坑实录

### 3.1 避坑一：P3651 桥 3.3 V 取电单侧方向性（`0x76 NV_ERR_NVLINK_CLOCK_ERROR`）
- **现象**：装满 6 条 P3651 2-slot 桥后，`nvidia-smi topo -m` 退化为 `PHB`，`dmesg` 反复报 `knvlinkCoreSetTxSublinkModeCallback: Error setting TX sublink mode. mode = 0x00000008` 且 48 条链路均在 400 ms 后报 `0x76`（`NV_ERR_NVLINK_CLOCK_ERROR`），尽管 `48/48` 链路均已通过 `RXDET` 并识别 `SLI_BRIDGE`。
- **根因**：P3651 桥按标准朝向安装时，其给桥上时钟电路供电的 3.3 V 引脚**仅从单侧接口取电**（对应每对槽位的高号槽，例如双路主板的 `SLOT4` / `SLOT8`）。如果供电侧插的是未短接 U11 的卡，桥上时钟无供电，导致 `MINION INITPLL` 锁相失败。
- **解决**：将**改过 U11 短接的卡换至每对桥接卡的供电侧槽位**（如 `CPU1 SLOT4` 与 `CPU2 SLOT8`）。换槽后首次开机即一次性起满 **48/48 条 `25 GB/s` 链路（双 `NV12`）**，零错误：

| 主板物理槽位 | GPU 序号 | 卡体规格与 U11 状态 | NVLink 拓扑 |
|---|---|---|---|
| `CPU1 SLOT2` | GPU 0 | 122 SM（未改 U11） | `GPU 0 ↔ GPU 1 = NV12` |
| `CPU1 SLOT4` | GPU 1 | **128 SM（已改 U11）** | `GPU 0 ↔ GPU 1 = NV12` |
| `CPU2 SLOT8` | GPU 2 | **128 SM（已改 U11）** | `GPU 2 ↔ GPU 3 = NV12` |
| `CPU2 SLOT6` | GPU 3 | 124 SM（未改 U11） | `GPU 2 ↔ GPU 3 = NV12` |

### 3.2 避坑二：PCIe ASPM 导致单卡降级 `Gen3 x8`
- **现象**：某张卡协商在 `PCIe Gen3 x8`，拖累跨 Socket `HierNv12` HostSHM 带宽。
- **解决**：在 `/etc/default/grub` 的 `GRUB_CMDLINE_LINUX_DEFAULT` 中加入 **`pcie_aspm=off`**，执行 `sudo update-grub` 并重启，4 卡即可对称协商至 **`PCIe Gen3 x16`（`16,16,16,16`）**，冷预填立涨 `+11%`、单流 `+2.7%`。

### 3.3 避坑三：清理旧 vLLM P2P 缓存与固定 PCI 排序
- 每次新增桥接器或调换槽位后，务必删除 `<recipe-dir>/cache/.cache/vllm/gpu_p2p_access_cache*`（[`ops/apply-to-recipe.sh`](../ops/apply-to-recipe.sh) 会自动清理），否则 vLLM 会沿用旧缓存退化回纯 HostSHM。
- 始终配置 **`CUDA_DEVICE_ORDER=PCI_BUS_ID`**，避免因 4 卡 SM 数不同（`122/124/128`）导致 CUDA 默认 `FASTEST_FIRST` 打乱 NV12 配对。

---

## 4. 双 NV12 实测带宽与双岛并发压测验收

测试程序：[`benchmarks/nvlink_p2p_bench_pair.cu`](../benchmarks/nvlink_p2p_bench_pair.cu) 与 [`benchmarks/nvlink_stress_atomic.cu`](../benchmarks/nvlink_stress_atomic.cu)（`CUDA_DEVICE_ORDER=PCI_BUS_ID`，逐字节校验）：

| 测试项 | `GPU 0 ↔ GPU 1`（`NV12`） | `GPU 2 ↔ GPU 3`（`NV12`） | 校验与误码 |
|---|---:|---:|---|
| `cudaDeviceCanAccessPeer` | `1 / 1` | `1 / 1` | PASS |
| 单向 `cudaMemcpyPeer`（正向 / 反向） | **`273.17 / 273.11 GB/s`** | **`273.06 / 273.27 GB/s`** | `errors = 0` |
| 单岛双向并发 `cudaMemcpyPeer` | **`425.60 GB/s`** | **`425.66 GB/s`** | `errors = 0/0` |
| Direct SM Kernel P2P 写 | **`233.06 GB/s`** | **`236.66 GB/s`** | `errors = 0` |
| **双岛同时满载并发压测** | **`425.41 GB/s`** | **`425.75 GB/s`** | **双岛聚合 `~851 GB/s`，`errors = 0`** |
| 跨卡 `atomicAdd_system`（`1,638,400` 次） | PASS | PASS | 计数精确一致 |
| 48 条链路均衡度与硬件误码（`nvidia-smi nvlink -e`） | 链路均值差 `<0.001%` | 链路均值差 `<0.001%` | **Replay / Recovery / CRC 全为 `0`** |
