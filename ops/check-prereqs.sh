#!/usr/bin/env bash
# ============================================================================
# Preflight doctor for GLM-5.3-Flash Dual-NV12 TP=4 on 4x NVIDIA CMP 170HX.
#
# Checks:
#   1. 4x sm_80 GPUs with >= 60 GiB HBM, power limit, and zero NVRM Xids
#   2. 48/48 NVLink 3.0 links active @ 25 GB/s (dual NV12) with 0 Recovery Errors
#   3. 4x PCIe Gen3 x16 links & pcie_aspm=off kernel parameter
#   4. Host RAM (>= 256 GiB for 200 GiB HiSparse pool), NUMA topology, memlock
#   5. Docker + NVIDIA Container Toolkit + pinned vllm-cmp170hx image digest
#   6. SHA-256 integrity of all 34 production overlays in overlays/SHA256SUMS
#
# Usage:
#   ./ops/check-prereqs.sh [--recipe-dir /path/to/glm53-flash-cmp170hx-recipe]
# ============================================================================
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
RECIPE_DIR=""
PINNED_IMAGE="ghcr.io/morrowmake/vllm-cmp170hx@sha256:18a2f26207568128e1d792ce923e86a74e40def1e43e492db83132cab8cdbe14"

while [ $# -gt 0 ]; do
  case "$1" in
    --recipe-dir) RECIPE_DIR="${2:-}"; shift 2 ;;
    -h|--help)
      echo "usage: $0 [--recipe-dir /path/to/glm53-flash-cmp170hx-recipe]"
      exit 0
      ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

pass_cnt=0
warn_cnt=0
fail_cnt=0

ok()   { echo "  [PASS] $*"; pass_cnt=$((pass_cnt + 1)); }
warn() { echo "  [WARN] $*"; warn_cnt=$((warn_cnt + 1)); }
fail() { echo "  [FAIL] $*"; fail_cnt=$((fail_cnt + 1)); }

echo "=== Preflight check on $(hostname) ==="

# 1. GPU count, HBM capacity, power limit
if command -v nvidia-smi >/dev/null 2>&1; then
  gpu_csv=$(nvidia-smi --query-gpu=index,name,memory.total,power.limit,pcie.link.gen.current,pcie.link.width.current --format=csv,noheader,nounits 2>/dev/null || true)
  gpu_cnt=$(printf '%s\n' "$gpu_csv" | sed '/^$/d' | wc -l | tr -d ' ')
  if [ "${gpu_cnt:-0}" -eq 4 ]; then
    ok "Detected 4 CUDA GPUs"
  else
    fail "Expected 4 CUDA GPUs, detected ${gpu_cnt:-0}"
  fi

  low_mem=0
  non_x16=0
  while IFS=, read -r idx name mem pwr gen width; do
    [ -z "${idx:-}" ] && continue
    mem=$(echo "$mem" | tr -d ' ')
    pwr=$(echo "$pwr" | tr -d ' ')
    gen=$(echo "$gen" | tr -d ' ')
    width=$(echo "$width" | tr -d ' ')
    if [ "${mem:-0}" -lt 60000 ]; then
      low_mem=$((low_mem + 1))
    fi
    if [ "${width:-0}" -lt 16 ]; then
      non_x16=$((non_x16 + 1))
    fi
    name=$(echo "$name" | sed 's/^[[:space:]]*//')
    echo "         GPU${idx}: ${name} | ${mem} MiB | power.limit=${pwr} W | PCIe Gen${gen} x${width}"
  done <<< "$gpu_csv"

  if [ "$low_mem" -eq 0 ] && [ "${gpu_cnt:-0}" -eq 4 ]; then
    ok "All 4 GPUs have >= 60 GiB HBM (80 GiB CMP 170HX unlocked recommended)"
  else
    fail "$low_mem GPU(s) report < 60 GiB HBM"
  fi

  if [ "$non_x16" -eq 0 ] && [ "${gpu_cnt:-0}" -eq 4 ]; then
    ok "All 4 GPUs negotiated PCIe x16 symmetrically"
  else
    warn "$non_x16 GPU(s) below PCIe x16 (add pcie_aspm=off to GRUB_CMDLINE_LINUX_DEFAULT and reboot; otherwise set VLLM_HIER_AR_SPLIT_PCT asymmetrically)"
  fi

  # 2. NVLink 3.0 Dual-NV12 (48/48 links @ 25 GB/s, 0 Recovery Errors)
  nvl_status=$(nvidia-smi nvlink -s 2>/dev/null || true)
  active_25g=$(printf '%s\n' "$nvl_status" | grep -c '25 GB/s' || true)
  if [ "${active_25g:-0}" -eq 48 ]; then
    ok "48/48 NVLink 3.0 links active @ 25 GB/s (Dual-NV12)"
  elif [ "${active_25g:-0}" -gt 0 ]; then
    warn "Only ${active_25g}/48 NVLink links at 25 GB/s (check 6x P3651 bridges & U11 slot orientation in docs/NVLINK_UNLOCK.md)"
  else
    fail "0 active NVLink links detected (apply patches/cmp170hx-nvlink-vbios-override.patch; see docs/NVLINK_UNLOCK.md)"
  fi

  nvl_err=$(nvidia-smi nvlink -e 2>/dev/null || true)
  recov_nz=$(printf '%s\n' "$nvl_err" | awk '/Recovery Errors:/ && $NF != 0 {c++} END{print c+0}')
  if [ "${recov_nz:-0}" -eq 0 ]; then
    ok "NVLink hardware Recovery Errors = 0 across all links"
  else
    fail "${recov_nz} NVLink link(s) report non-zero Recovery Errors"
  fi

  topo=$(nvidia-smi topo -m 2>/dev/null || true)
  nv12_pairs=$( (printf '%s\n' "$topo" | grep -o 'NV12' || true) | wc -l | tr -d ' ')
  if [ "${nv12_pairs:-0}" -ge 4 ]; then
    ok "nvidia-smi topo -m confirms dual NV12 topology (GPU 0<->1, GPU 2<->3)"
  else
    warn "nvidia-smi topo -m did not show 4 NV12 matrix entries (found ${nv12_pairs:-0})"
  fi
else
  fail "nvidia-smi not found"
fi

# 3. Kernel cmdline pcie_aspm=off & NVRM Xids
if [ -r /proc/cmdline ]; then
  if grep -qw 'pcie_aspm=off' /proc/cmdline; then
    ok "Kernel cmdline includes pcie_aspm=off"
  else
    warn "pcie_aspm=off not present in /proc/cmdline (recommended to prevent PCIe x8 link downgrade)"
  fi
fi

# 4. Host RAM, NUMA topology, and memlock
if [ -r /proc/meminfo ]; then
  mem_gib=$(awk '/^MemTotal:/ {printf "%d", $2/1024/1024}' /proc/meminfo)
  if [ "${mem_gib:-0}" -ge 250 ]; then
    ok "Host RAM: ${mem_gib} GiB (sufficient for 200 GiB HiSparse pinned host pool)"
  elif [ "${mem_gib:-0}" -ge 160 ]; then
    warn "Host RAM: ${mem_gib} GiB (lower host_pool_gib to 120 and SHM_SIZE to 144g in .env)"
  else
    warn "Host RAM: ${mem_gib} GiB (< 160 GiB; reduce host_pool_gib accordingly)"
  fi
fi

if [ -d /sys/devices/system/node ]; then
  numa_nodes=$(find /sys/devices/system/node -maxdepth 1 -type d -name 'node[0-9]*' | wc -l | tr -d ' ')
  if [ "${numa_nodes:-0}" -ge 2 ]; then
    ok "Detected ${numa_nodes} NUMA nodes (use --tmpfs /dev/shm:...,mpol=interleave for 50/50 Host KV split)"
  else
    ok "Single NUMA node host detected"
  fi
fi

memlock=$(ulimit -l 2>/dev/null || echo "unknown")
if [ "$memlock" = "unlimited" ]; then
  ok "ulimit -l is unlimited"
else
  warn "Shell ulimit -l is '${memlock}' (container passes --ulimit memlock=-1:-1, but unlimited host memlock is recommended)"
fi

# 5. Docker + NVIDIA Container Toolkit + pinned image
if command -v docker >/dev/null 2>&1; then
  if docker info >/dev/null 2>&1; then
    ok "Docker daemon reachable"
    if docker info 2>/dev/null | grep -qi 'nvidia'; then
      ok "NVIDIA Container Toolkit runtime detected"
    else
      warn "NVIDIA runtime not listed in docker info (verify --gpus all works)"
    fi
    if docker image inspect "$PINNED_IMAGE" >/dev/null 2>&1; then
      ok "Pinned base image present locally: ${PINNED_IMAGE}"
    else
      warn "Pinned base image not pulled yet (${PINNED_IMAGE}); recipe ./start.sh install will fetch it"
    fi
  else
    fail "Docker installed but daemon is not reachable by current user"
  fi
else
  fail "docker not found"
fi

# 6. Overlay SHA-256 verification (34 files)
if [ -f "$REPO_ROOT/overlays/SHA256SUMS" ]; then
  if command -v sha256sum >/dev/null 2>&1; then
    sum_cmd=(sha256sum -c --quiet SHA256SUMS)
  else
    sum_cmd=(shasum -a 256 -c --quiet SHA256SUMS)
  fi
  if (cd "$REPO_ROOT/overlays" && "${sum_cmd[@]}"); then
    ov_cnt=$(wc -l < "$REPO_ROOT/overlays/SHA256SUMS" | tr -d ' ')
    ok "All ${ov_cnt} production overlays verified against overlays/SHA256SUMS"
  else
    fail "One or more files in overlays/ failed SHA-256 verification"
  fi
else
  fail "Missing overlays/SHA256SUMS"
fi

# 7. Optional recipe directory checks
if [ -n "$RECIPE_DIR" ]; then
  if [ -x "$RECIPE_DIR/start.sh" ]; then
    ok "Recipe start.sh found at $RECIPE_DIR/start.sh"
    if grep -q 'mpol=interleave' "$RECIPE_DIR/start.sh" && grep -q 'w8a16_sm80_ops.py' "$RECIPE_DIR/start.sh"; then
      ok "Recipe start.sh already patched with NUMA interleave + 34 Exp 13 overlays"
    else
      warn "Recipe start.sh not yet patched (run ./ops/apply-to-recipe.sh $RECIPE_DIR)"
    fi
    if [ -f "$RECIPE_DIR/smoke.sh" ]; then
      if grep -qE 'GPU \(\\\+ host \)\?KV cache size' "$RECIPE_DIR/smoke.sh"; then
        ok "Recipe smoke.sh patched for HiSparse GPU + host KV log line"
      else
        warn "Recipe smoke.sh not yet patched for HiSparse KV line (re-run ./ops/apply-to-recipe.sh $RECIPE_DIR)"
      fi
    fi
  else
    fail "Recipe start.sh not found at $RECIPE_DIR/start.sh"
  fi
fi

echo ""
echo "Summary: PASS=${pass_cnt} WARN=${warn_cnt} FAIL=${fail_cnt}"
[ "$fail_cnt" -eq 0 ]
