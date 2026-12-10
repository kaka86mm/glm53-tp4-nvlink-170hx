#!/usr/bin/env bash
# ============================================================================
# Wire all 34 Exp 13 overlays + NUMA-interleaved /dev/shm into a clone of
# https://github.com/Morrowmake/glm53-flash-cmp170hx-recipe
#
# Usage:
#   ./ops/apply-to-recipe.sh /path/to/glm53-flash-cmp170hx-recipe [--install-env] [--cvec /path/to/cvec.safetensors]
#
# What it modifies (idempotently, with timestamped .bak backups):
#   1. start.sh:
#      - adds CUDA_DEVICE_ORDER to CONTAINER_KEYS
#      - replaces `--shm-size "$SHM_SIZE"` with NUMA-interleaved tmpfs + unlimited memlock
#      - mounts all 34 read-only overlays from <this-repo>/overlays/
#      - updates kv_line() regex to match "GPU + host KV cache size"
#   2. Clears stale vLLM P2P cache (`cache/.cache/vllm/gpu_p2p_access_cache*`)
#      so newly enabled Dual-NV12 links are rediscovered cleanly.
#   3. With --install-env, writes ops/env.example to <recipe-dir>/.env (backing up any existing .env).
# ============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
OVERLAYS_DIR="$REPO_ROOT/overlays"

RECIPE_DIR=""
INSTALL_ENV=0
CVEC_PATH=""

while [ $# -gt 0 ]; do
  case "$1" in
    --install-env) INSTALL_ENV=1; shift ;;
    --cvec) CVEC_PATH="${2:-}"; shift 2 ;;
    -h|--help)
      sed -n '2,20p' "$0" | sed 's/^# \{0,1\}//'
      exit 0
      ;;
    -*)
      echo "Unknown option: $1" >&2
      exit 2
      ;;
    *)
      if [ -z "$RECIPE_DIR" ]; then
        RECIPE_DIR="$1"
        shift
      else
        echo "Unexpected positional argument: $1" >&2
        exit 2
      fi
      ;;
  esac
done

if [ -z "$RECIPE_DIR" ]; then
  echo "Usage: $0 /path/to/glm53-flash-cmp170hx-recipe [--install-env] [--cvec /path/to/cvec.safetensors]" >&2
  exit 2
fi

RECIPE_DIR="$(cd "$RECIPE_DIR" && pwd)"
START_SH="$RECIPE_DIR/start.sh"
[ -f "$START_SH" ] || { echo "ERROR: $START_SH not found" >&2; exit 1; }

if [ -n "$CVEC_PATH" ] && [ ! -f "$CVEC_PATH" ]; then
  echo "ERROR: --cvec file not found: $CVEC_PATH" >&2
  exit 1
fi

TS="$(date +%Y%m%d-%H%M%S)"
cp -a "$START_SH" "${START_SH}.bak-${TS}"
echo "[apply] Backed up ${START_SH} -> ${START_SH}.bak-${TS}"

python3 - "$START_SH" "$OVERLAYS_DIR" "$CVEC_PATH" <<'PYEOF'
import os
import re
import sys

start_sh, overlays_dir, cvec_path = sys.argv[1], sys.argv[2], sys.argv[3]
src = open(start_sh, "r", encoding="utf-8").read()

# 1. Ensure CUDA_DEVICE_ORDER is in CONTAINER_KEYS
if 'CUDA_DEVICE_ORDER' not in src:
    src2, n = re.subn(
        r'^CONTAINER_KEYS="',
        'CONTAINER_KEYS="CUDA_DEVICE_ORDER ',
        src,
        count=1,
        flags=re.M,
    )
    if n == 0:
        raise SystemExit("ERROR: Could not locate CONTAINER_KEYS in start.sh")
    src = src2

# 2. Ensure NUMA-interleaved /dev/shm + unlimited memlock
shm_target = '--gpus all --tmpfs "/dev/shm:rw,nosuid,nodev,mode=1777,size=$SHM_SIZE,mpol=interleave" --ulimit memlock=-1:-1'
if shm_target not in src:
    src2, n = re.subn(
        r'--gpus all --shm-size "\$SHM_SIZE"',
        shm_target,
        src,
        count=1,
    )
    if n == 0:
        raise SystemExit('ERROR: Could not locate `--gpus all --shm-size "$SHM_SIZE"` in start.sh')
    src = src2

# 3. Remove any previously inserted overlay block (idempotent re-apply)
BEGIN_MARK = "    # --- BEGIN glm53-tp4-nvlink-170hx overlays ---"
END_MARK = "    # --- END glm53-tp4-nvlink-170hx overlays ---"
src = re.sub(
    re.escape(BEGIN_MARK) + r".*?" + re.escape(END_MARK) + r"\n?",
    "",
    src,
    flags=re.S,
)

mounts = [
    ("model.py", "/opt/vllm-src/vllm/models/glm5next/common/model.py"),
    ("shared_offload_region.py", "/opt/vllm-src/vllm/v1/kv_offload/cpu/shared_offload_region.py"),
    ("custom_all_reduce.py", "/opt/vllm-src/vllm/distributed/device_communicators/custom_all_reduce.py"),
    ("host_shm_all_reduce.py", "/opt/vllm-src/vllm/sm80/distributed/host_shm_all_reduce.py"),
    ("kda_decode.py", "/opt/vllm-src/vllm/models/glm5next/nvidia/ops/kda_decode.py"),
    ("recover.py", "/opt/vllm-src/vllm/sm80/kernels/kda/recover.py"),
    ("kda_prefill.py", "/opt/vllm-src/vllm/models/glm5next/nvidia/ops/kda_prefill.py"),
    ("mhc_decode.py", "/opt/vllm-src/vllm/sm80/kernels/mhc/decode.py"),
    ("thin_gemm_v74.py", "/opt/vllm-src/vllm/sm80/kernels/thin_gemm/thin_gemm_v74.py"),
    ("sm80_communicator.py", "/opt/vllm-src/vllm/sm80/distributed/communicator.py"),
    ("marlin_prefill.py", "/opt/vllm-src/vllm/sm80/kernels/marlin_moe/prefill.py"),
    ("sparse_indexer.py", "/opt/vllm-src/vllm/models/glm5next/nvidia/sparse_indexer.py"),
    ("indexer.py", "/opt/vllm-src/vllm/v1/attention/backends/mla/indexer.py"),
    ("gpu_v2_model_runner.py", "/opt/vllm-src/vllm/v1/worker/gpu/model_runner.py"),
    ("dflash_speculator.py", "/opt/vllm-src/vllm/v1/worker/gpu/spec_decode/dflash/speculator.py"),
    ("kda_checkpoint.py", "/opt/vllm-src/vllm/model_executor/layers/mamba/kda_checkpoint.py"),
    ("common_kda.py", "/opt/vllm-src/vllm/models/glm5next/common/kda.py"),
    ("sparse_prefill_mla.py", "/opt/vllm-src/vllm/sm80/kernels/attention/sparse_prefill_mla.py"),
    ("config_vllm.py", "/opt/vllm-src/vllm/config/vllm.py"),
    ("hisparse_layout.py", "/opt/vllm-src/vllm/v1/hisparse/layout.py"),
    ("hisparse_runtime.py", "/opt/vllm-src/vllm/v1/hisparse/runtime.py"),
    ("triton_mla_sparse.py", "/opt/vllm-src/vllm/sm80/attention/triton_mla_sparse.py"),
    ("triton_mqa_logits.py", "/opt/vllm-src/vllm/sm80/kernels/attention/triton_mqa_logits.py"),
    ("hisparse_binding.py", "/opt/vllm-src/vllm/v1/hisparse/binding.py"),
    ("hisparse_worker.py", "/opt/vllm-src/vllm/distributed/kv_transfer/kv_connector/v1/hisparse/worker.py"),
    ("mla_attention.py", "/opt/vllm-src/vllm/model_executor/layers/attention/mla_attention.py"),
    ("index_group.py", "/opt/vllm-src/vllm/v1/attention/backends/mla/index_group.py"),
    ("sm80_kda.py", "/opt/vllm-src/vllm/models/glm5next/nvidia/sm80_kda.py"),
    ("recoverssm.py", "/opt/vllm-src/vllm/v1/worker/gpu/model_states/recoverssm.py"),
    ("hisparse_fast_ops.py", "/opt/vllm-src/vllm/v1/hisparse/fast_ops.py"),
    ("w8a16_sm80_ops.py", "/opt/vllm-src/vllm/sm80/kernels/thin_gemm/w8a16_sm80_ops.py"),
    ("thin_gemm_init.py", "/opt/vllm-src/vllm/sm80/kernels/thin_gemm/__init__.py"),
    ("thin_gemm_concat.py", "/opt/vllm-src/vllm/sm80/kernels/thin_gemm/concat.py"),
    ("thin_gemm_warmup.py", "/opt/vllm-src/vllm/sm80/kernels/thin_gemm/warmup.py"),
]

for fname, _ in mounts:
    full = os.path.join(overlays_dir, fname)
    if not os.path.isfile(full):
        raise SystemExit(f"ERROR: Missing overlay file: {full}")

lines = [BEGIN_MARK, "    CRUN+=("]
for i, (fname, dst) in enumerate(mounts):
    prefix = "        " if i > 0 else ""
    lines[-1] += f'{prefix}-v "{overlays_dir}/{fname}:{dst}:ro"'
    if i < len(mounts) - 1 or cvec_path:
        lines.append("")
if cvec_path:
    abs_cvec = os.path.abspath(cvec_path)
    lines[-1] += f'        -v "{abs_cvec}:/glm1114/cvec.safetensors:ro"'
    lines.append('        -e "GLM5_CVEC=/glm1114/cvec.safetensors"')
lines[-1] += ")"
lines.append(END_MARK)
block = "\n".join(lines) + "\n"

anchor = '    CRUN+=(-v "$CACHE_DIR:/cache"'
if anchor not in src:
    raise SystemExit(f"ERROR: Could not locate `{anchor}` in start.sh")
src = src.replace(anchor, block + anchor, 1)

# 4. Match "GPU + host KV cache size" in kv_line()
src = src.replace(
    "grep -h 'GPU KV cache size'",
    "grep -hE 'GPU (\\+ host )?KV cache size'",
)

with open(start_sh, "w", encoding="utf-8") as f:
    f.write(src)
print(f"[apply] Patched {start_sh} with {len(mounts)} overlays + NUMA interleave")
PYEOF

chmod +x "$START_SH"

# Also patch smoke.sh so `./start.sh smoke` prints "GPU + host KV cache size"
SMOKE_SH="$RECIPE_DIR/smoke.sh"
if [ -f "$SMOKE_SH" ]; then
  if grep -q 'grep -h "GPU KV cache size"' "$SMOKE_SH"; then
    cp -a "$SMOKE_SH" "${SMOKE_SH}.bak-${TS}"
    python3 - "$SMOKE_SH" <<'PYEOF'
import sys
p = sys.argv[1]
s = open(p, "r", encoding="utf-8").read()
s = s.replace(
    'grep -h "GPU KV cache size"',
    'grep -hE "GPU (\\+ host )?KV cache size"',
)
open(p, "w", encoding="utf-8").write(s)
PYEOF
    chmod +x "$SMOKE_SH"
    echo "[apply] Patched $SMOKE_SH for HiSparse GPU + host KV cache line"
  fi
fi

# Clear stale vLLM P2P cache so freshly unlocked NVLink links are discovered
if [ -d "$RECIPE_DIR/cache/.cache/vllm" ]; then
  rm -f "$RECIPE_DIR/cache/.cache/vllm"/gpu_p2p_access_cache*
  echo "[apply] Cleared stale vLLM P2P access cache files"
fi

if [ "$INSTALL_ENV" -eq 1 ]; then
  if [ -f "$RECIPE_DIR/.env" ]; then
    cp -a "$RECIPE_DIR/.env" "$RECIPE_DIR/.env.bak-${TS}"
    echo "[apply] Backed up existing .env -> .env.bak-${TS}"
  fi
  cp "$SCRIPT_DIR/env.example" "$RECIPE_DIR/.env"
  echo "[apply] Installed $SCRIPT_DIR/env.example -> $RECIPE_DIR/.env"
  echo "[apply] NOTE: Edit API_KEY and HOST in $RECIPE_DIR/.env before exposing externally!"
fi

echo "[apply] Done. Next:"
echo "  1. Run: ./ops/check-prereqs.sh --recipe-dir \"$RECIPE_DIR\""
echo "  2. Launch: cd \"$RECIPE_DIR\" && ./start.sh restart"
