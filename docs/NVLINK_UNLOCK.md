# Flashless CMP 170HX NVLink 3.0 Unlock & Dual-NV12 Hardware Bringup Guide

**English** · [简体中文](NVLINK_UNLOCK.zh-CN.md) · [Optimization Deep Dive](OPTIMIZATION.md) · [Back to README](../README.md)

This guide documents how to unlock all **12 NVLink 3.0 lanes per card (`48/48` links @ `25 GB/s`, `851 GB/s` concurrent dual-island P2P)** on **4× NVIDIA CMP 170HX** GPUs **without flashing SPI VBIOS ROMs**, plus two critical hardware pitfalls (**P3651 3.3 V slot-directionality** and **ASPM PCIe `x8` downgrade**).

---

## 1. Root Cause (Hardware Fuses vs VBIOS BIT `'I'` Table)

1. **Silicon & Hardware Fuses Are Fully Intact**:
   - Reading BAR0 on all four CMP 170HX GPUs confirms:
     - `OPT_NVLINK_DISABLE (0x820684) = 0x0`
     - `OPT_NVLINK_DEFECTIVE (0x82068c) = 0x0`
     - `STATUS_OPT_NVLINK (0x820db8) = 0x0`
   - PTOP (`0x22938` / `0x22940` / `0x22948`) exposes all 3 `IOCTRL` blocks (`0x00a00000`, `0x00a40000`, `0x00a80000`).
   - `NV2080_CTRL_CMD_NVLINK_GET_NVLINK_CAPS (0x20803001)` already reports `capsTbl = 0x0000151f` (NVLink 3.0 capable), yet `discoveredLinkMask = 0x0` and `enabledLinkMask = 0x0`.
2. **Exact 12-Bit Lock Inside CMP VBIOS**:
   - Inspecting PROM (`0x300000`) shows a `262 KiB` VBIOS (`0x005e00`, length `0x41a00`: `0x6200` base PCI ROM + 2 `NPDS` extensions).
   - Inside the base ROM BIT table (`+0x00b0`), Token `'I'` (`0x49`, `BIT_TOKEN_NVINIT_PTRS`) at `+0x1c` (`NvlinkConfigDataPtr = 0x5fb5`) points to a complete, valid `NVLINK_CONFIG_DATA_HEADER_20` (`02 08 01 01 07 0c 00 00` — 12 links, 7 bytes each) carrying intact A100 50 Gbps / RXDET / SLM / TXTRAIN settings.
   - **The only disabled bit** is byte 0 bit 0 of each entry: `nvLinkparam0 = 0x79` (`NV_NVLINK_VBIOS_PARAM0_LINK_DISABLE = 1`). Signed firmware `gsp_tu10x.bin` (`615.71.09`) reads those 12 bits into `vbiosDisabledLinkMask = 0xfff`, skipping link discovery and training.

---

## 2. Flashless Runtime Bypass via Signed GSP-RM `vbiosOverrideArgs`

Disassembling NVIDIA's production signed `gsp_tu10x.bin` (`615.71.09`) confirms that GSP natively supports a host-provided VBIOS override image:
- On boot, GSP inspects `GSP_ARGUMENTS_CACHED.vbiosOverrideArgs.{pa, size}` (`+0xa8` / `+0xb0`) **before** reading hardware PROM `0x300000`.
- If populated, GSP DMAs the VBIOS image from contiguous uncached host sysmem into `pVbios->pImage` and validates standard PCI ROM headers, BIT structure, and the 8-bit ROM checksum (no external flasher required).

### Kernel Patch Behavior ([`patches/cmp170hx-nvlink-vbios-override.patch`](../patches/cmp170hx-nvlink-vbios-override.patch))

Active strictly when `devId == 0x20C2 || devId == 0x2082` and `OPT_NVLINK_DISABLE == 0`:
1. After `kgspInitRm_IMPL` reads `pVbiosImg`, dynamically parses `PCIR` → `BIT` → Token `'I'` → `NVLINK_CONFIG_DATA_HEADER_20`.
2. Allocates a `264 KiB` (`RM_ALIGN_UP(0x41a00, 4096)`) contiguous physical sysmem buffer per GPU and copies the card's original VBIOS.
3. Clears bit 0 of `nvLinkparam0` (`0x79 → 0x78`) across all 12 link records and adjusts the final base-ROM checksum byte (`+12`, verifying 8-bit sum `== 0x00`).
4. Populates `pGspArgs->vbiosOverrideArgs.{pa, size}` in `kgspPopulateGspRmInitArgs` and frees the buffer cleanly on driver unload.
5. **Zero SPI flash modification, zero fuse changes, zero brick risk, instant rollback.**

### Applying & Building

> [!NOTE]
> **Patch Stacking Order**: `patches/cmp170hx-nvlink-vbios-override.patch` layers on top of the **`cmpunlocker` (`615.71.09`)** open-kernel patch series (it gates on `cmpunlocker`'s `_kgspSec2PostblTimingEnabled(pGpu)` CMP 170HX `devId 0x20C2/0x2082` helper). If porting standalone onto a vanilla `open-gpu-kernel-modules` tree without `cmpunlocker`, replace that check with an explicit PCI Device ID guard for `0x20C2` / `0x2082`.

Apply [`patches/cmp170hx-nvlink-vbios-override.patch`](../patches/cmp170hx-nvlink-vbios-override.patch) inside your `cmpunlocker` / NVIDIA open-gpu-kernel-modules (`615.71.09`) driver tree, build & install `nvidia.ko`, run `sudo depmod -a`, and reboot.

Expected `dmesg` confirmation on all 4 cards:
```text
GPU0..3: CMP_NVLINK: VBIOS override armed ... size=0x41a00 baseLen=0x6200 nvlOff=0x5fb5 cleared=12/12 csum=0x00
GPU0..3: CMP_NVLINK: pre-filter ioctrlMask=0x7 discovered=0xfff vbiosDis=0x0 initDis=0x0
GPU0..3: CMP_NVLINK: ENABLE_LINKS OK enabled=0xfff ...
```

---

## 3. Critical Hardware Pitfalls & Fixes

### 3.1 Pitfall #1: P3651 Bridge 3.3 V Single-Side Power Directionality (`0x76 NV_ERR_NVLINK_CLOCK_ERROR`)
- **Symptom**: With 6× NVIDIA P3651 2-slot bridges installed, `nvidia-smi topo -m` falls back to `PHB` and `dmesg` logs `knvlinkCoreSetTxSublinkModeCallback: Error setting TX sublink mode. mode = 0x00000008` with `0x76` (`NV_ERR_NVLINK_CLOCK_ERROR`) after 400 ms on every link despite `48/48` links passing `RXDET` (`SLI_BRIDGE` detected).
- **Root Cause**: The P3651 bridge draws 3.3 V clock-generator power from **only one physical connector side** (corresponding to the higher-numbered PCIe slot of each pair, e.g. `SLOT4` on Socket 0 and `SLOT8` on Socket 1). On CMP 170HX boards without the U11 3.3 V bridge mod, placing an unmodified card in the bridge's power-supply slot leaves `MINION INITPLL` without a reference clock!
- **Fix**: Place your **U11-modified card on the power-supply side of each P3651 pair** (`SLOT4` / `GPU 1` on Socket 0 and `SLOT8` / `GPU 2` on Socket 1). On first boot after swapping slots, all **48/48 links train to `25 GB/s` (Dual `NV12`)** cleanly with zero errors:

| Motherboard Slot | GPU Index | Card Variant | NVLink Pair |
|---|---|---|---|
| `CPU1 SLOT2` | GPU 0 | 122 SM (stock U11) | `GPU 0 ↔ GPU 1 = NV12` |
| `CPU1 SLOT4` | GPU 1 | **128 SM (U11 bridged)** | `GPU 0 ↔ GPU 1 = NV12` |
| `CPU2 SLOT8` | GPU 2 | **128 SM (U11 bridged)** | `GPU 2 ↔ GPU 3 = NV12` |
| `CPU2 SLOT6` | GPU 3 | 124 SM (stock U11) | `GPU 2 ↔ GPU 3 = NV12` |

### 3.2 Pitfall #2: PCIe ASPM Downgrading a Card to `Gen3 x8`
- **Symptom**: `nvidia-smi --query-gpu=pcie.link.gen.current,pcie.link.width.current --format=csv` reports one GPU stuck at `Gen3 x8`, bottlenecking cross-socket `HierNv12` HostSHM bandwidth.
- **Fix**: Add **`pcie_aspm=off`** to `GRUB_CMDLINE_LINUX_DEFAULT` in `/etc/default/grub`, run `sudo update-grub`, and reboot. All four cards negotiate **`PCIe Gen3 x16` (`16,16,16,16`)**, immediately unlocking `+11%` prefill and `+2.7%` 1u decode.

### 3.3 Pitfall #3: Stale vLLM P2P Access Cache
- After adding bridges or changing slots, always delete `<recipe-dir>/cache/.cache/vllm/gpu_p2p_access_cache*` (handled automatically by [`ops/apply-to-recipe.sh`](../ops/apply-to-recipe.sh)), otherwise vLLM reuses stale `"0->1": false` entries and falls back to slow host-only SHM.
- Always set **`CUDA_DEVICE_ORDER=PCI_BUS_ID`** so CUDA device indices align with `nvidia-smi` NVLink pairs even when cards have differing SM counts (`122/124/128`).

---

## 4. Verified Dual-NV12 Bandwidth & Stress Measurements

Measured with [`benchmarks/nvlink_p2p_bench_pair.cu`](../benchmarks/nvlink_p2p_bench_pair.cu) and [`benchmarks/nvlink_stress_atomic.cu`](../benchmarks/nvlink_stress_atomic.cu) (`CUDA_DEVICE_ORDER=PCI_BUS_ID`, byte-verified):

| Benchmark | `GPU 0 ↔ GPU 1` (`NV12`) | `GPU 2 ↔ GPU 3` (`NV12`) | Verification |
|---|---:|---:|---|
| `cudaDeviceCanAccessPeer` | `1 / 1` | `1 / 1` | PASS |
| Unidirectional `cudaMemcpyPeer` (fwd / rev) | **`273.17 / 273.11 GB/s`** | **`273.06 / 273.27 GB/s`** | `errors = 0` |
| Bidirectional concurrent `cudaMemcpyPeer` (single island) | **`425.60 GB/s`** | **`425.66 GB/s`** | `errors = 0/0` |
| Direct SM Kernel P2P Write | **`233.06 GB/s`** | **`236.66 GB/s`** | `errors = 0` |
| **Simultaneous Dual-Island Full-Load Stress** | **`425.41 GB/s`** | **`425.75 GB/s`** | **Aggregate `~851 GB/s`, `errors = 0`** |
| Cross-GPU `atomicAdd_system` (`1,638,400` ops) | PASS | PASS | Exact count |
| 48-Link Hardware Counters (`nvidia-smi nvlink -e`) | `<0.001%` link skew | `<0.001%` link skew | **Replay / Recovery / CRC = `0`** |
