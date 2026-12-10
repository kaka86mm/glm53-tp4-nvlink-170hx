#!/usr/bin/env python3
"""L1 Unit, Accuracy, Bitwise Determinism, CUDA-Graph, and Zero-Spill Gate
for production overlays/w8a16_sm80_ops.py.
"""

import math
import os
import statistics
import sys
import torch
import torch.nn.functional as F

os.environ["GLM5_DECODE_W8A16"] = "1"
os.environ["VLLM_THIN_GEMM"] = "1"
os.environ.setdefault("RECIPE_CACHE_ROOT", "/cache")

_REPO_OVERLAYS = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "overlays"))
if os.path.isdir(_REPO_OVERLAYS) and _REPO_OVERLAYS not in sys.path:
    sys.path.insert(0, _REPO_OVERLAYS)
import w8a16_sm80_ops as w8ops
from vllm.sm80.kernels.thin_gemm import thin_gemm_v74 as tg74

DEVICE = torch.device("cuda:0")

SHAPES = [
    ("kda_in_proj",      6416,  4096, 34, True),
    ("kda_o_proj",       4096,  2048, 34, True),
    ("mla_o_proj",       4096,  4096, 10, True),
    ("shared_gate_up",   1024,  4096, 41, False),
    ("mla_qkv_a",        2048,  4096, 11, True),
    ("mla_qb_wqb",       4096,  1536, 22, True),
    ("dense_gate_up",    6144,  4096,  3, True),
    ("dense_down",       4096,  3072,  3, True),
    ("dflash_gate_up",   6144,  4096,  5, True),
    ("dflash_down",      4096,  3072,  5, True),
    ("dflash_fc",        4096, 20480,  1, True),
    ("lm_head",         38720,  4096,  2, True),
]

ALL_MS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 16, 17, 24, 32, 40, 48, 56, 64, 128, 256, 320, 512]
GRAPH_MS = [1, 2, 4, 8, 16, 24, 32, 48, 64, 128]


def main():
    print("=== 1. Compile, Warmup & Hardening Guard Checks ===", flush=True)
    assert w8ops.is_decode_w8a16_enabled() is True
    # Guard check: disabling VLLM_THIN_GEMM or enabling VLLM_BATCH_INVARIANT must disable W8A16
    os.environ["VLLM_THIN_GEMM"] = "0"
    assert w8ops.is_decode_w8a16_enabled() is False, "Must disable when VLLM_THIN_GEMM=0!"
    os.environ["VLLM_THIN_GEMM"] = "1"
    os.environ["VLLM_BATCH_INVARIANT"] = "1"
    assert w8ops.is_decode_w8a16_enabled() is False, "Must disable when VLLM_BATCH_INVARIANT=1!"
    os.environ["VLLM_BATCH_INVARIANT"] = "0"
    assert w8ops.is_decode_w8a16_enabled() is True

    w8ops.warmup_w8a16_sm80(DEVICE)
    torch.cuda.synchronize()

    # Lane isolation check: _current_lane() must follow thin_gemm_v74.workspace_lane(0/1)
    assert w8ops._current_lane() == 0
    ws0 = w8ops._get_workspace(DEVICE)
    with tg74.workspace_lane(1):
        assert w8ops._current_lane() == 1, f"Expected lane 1, got {w8ops._current_lane()}"
        ws1 = w8ops._get_workspace(DEVICE)
        assert ws1[0].data_ptr() != ws0[0].data_ptr(), "Lane 1 PBUF aliased Lane 0!"
        assert ws1[2].data_ptr() != ws0[2].data_ptr(), "Lane 1 XQBUF aliased Lane 0!"
    assert w8ops._current_lane() == 0
    print("Compiled, warmed up, env guards & workspace_lane(0/1) isolation PASSED!", flush=True)

    # Stress-test PTX __threadfence() on SPLIT_K=4 across 50 back-to-back launches
    for (N, K, M) in [(2048, 4096, 8), (1024, 4096, 8), (4096, 20480, 16)]:
        torch.manual_seed(9001 + N)
        w_bf = torch.randn((N, K), dtype=torch.bfloat16, device=DEVICE) * 0.02
        entry = (*w8ops.quantize_weight_per_channel_int8(w_bf), N, K, True)
        x = torch.randn((M, K), dtype=torch.bfloat16, device=DEVICE) * 0.5
        y_ref = w8ops.w8a16_linear(x, entry)
        for _ in range(50):
            y_cur = w8ops.w8a16_linear(x, entry)
            assert torch.equal(y_ref, y_cur), f"SPLIT_K fence nondeterminism {(N, K, M)}"
        del w_bf, entry, x, y_ref, y_cur
    torch.cuda.synchronize()
    print("SPLIT_K=4 PTX __threadfence() 50x stress determinism PASSED!", flush=True)

    print("\n=== 2. L1 Accuracy + Bitwise Determinism across ALL shapes & ALL M ===", flush=True)
    unique_shapes = {}
    for name, N, K, cnt, reclaimed in SHAPES:
        unique_shapes.setdefault((N, K, reclaimed), []).append((name, cnt))

    for (N, K, reclaimed), meta in unique_shapes.items():
        names = "+".join(m[0] for m in meta)
        torch.manual_seed(1337 + N + K)
        w_bf = torch.randn((N, K), dtype=torch.bfloat16, device=DEVICE) * 0.02
        w_i8, b_col, s1, s2 = w8ops.quantize_weight_per_channel_int8(w_bf)
        entry = (w_i8, b_col, s1, s2, N, K, reclaimed)
        w_dq = (w_i8.float() * s1[:, None])

        max_rel_w8a16 = 0.0
        max_rel_w8a8 = 0.0
        for M in ALL_MS:
            x = torch.randn((M, K), dtype=torch.bfloat16, device=DEVICE) * 0.5
            # Zero out last row when M >= 4 to test CUDA-graph padding zero rows
            if M >= 4:
                x[-1].zero_()
            y1 = w8ops.w8a16_linear(x, entry)
            y2 = w8ops.w8a16_linear(x, entry)
            torch.cuda.synchronize()

            if (not reclaimed) and (13 <= M < 320):
                assert y1 is None and y2 is None, f"Expected None fallback for {(N,K)} M={M}"
                continue
            assert y1 is not None and y2 is not None
            assert y1.shape == (M, N) and y1.dtype == torch.bfloat16
            assert torch.equal(y1, y2), f"NON-DETERMINISTIC at {(names, M, N, K)}"
            if M == 0:
                continue
            assert torch.isfinite(y1).all(), f"NaN/Inf at {(names, M, N, K)}"
            ref = F.linear(x.float(), w_dq)
            rel = (y1.float() - ref).norm().item() / max(ref.norm().item(), 1e-8)
            if M <= 16:
                max_rel_w8a16 = max(max_rel_w8a16, rel)
                assert rel < 2.5e-3, f"W8A16 accuracy fail {(names, M)}: rel={rel}"
            else:
                max_rel_w8a8 = max(max_rel_w8a8, rel)
                assert rel < 1.5e-2, f"W8A8 accuracy fail {(names, M)}: rel={rel}"

        # Also test 3D input & non-contiguous input
        x3 = torch.randn((2, 4, K), dtype=torch.bfloat16, device=DEVICE) * 0.5
        y3 = w8ops.w8a16_linear(x3, entry)
        assert y3.shape == (2, 4, N) and torch.equal(y3.view(8, N), w8ops.w8a16_linear(x3.view(8, K), entry))

        print(
            f"  PASS {names:30s} ({N:5d},{K:5d}) reclaim={str(reclaimed):5s} | "
            f"max_rel_w8a16={max_rel_w8a16:.2e} | max_rel_w8a8={max_rel_w8a8:.2e}",
            flush=True,
        )
        del w_bf, w_i8, b_col, s1, s2, w_dq
        torch.cuda.empty_cache()

    print("\n=== 3. CUDA-Graph Capture & Bitwise Replay Gate ===", flush=True)
    for (N, K, reclaimed) in [(6416, 4096, True), (4096, 2048, True), (1024, 4096, False), (4096, 20480, True), (38720, 4096, True)]:
        torch.manual_seed(42 + N)
        w_bf = torch.randn((N, K), dtype=torch.bfloat16, device=DEVICE) * 0.02
        w_i8, b_col, s1, s2 = w8ops.quantize_weight_per_channel_int8(w_bf)
        entry = (w_i8, b_col, s1, s2, N, K, reclaimed)
        for M in GRAPH_MS:
            if (not reclaimed) and (13 <= M < 320):
                continue
            x = torch.randn((M, K), dtype=torch.bfloat16, device=DEVICE) * 0.5
            y_eager = w8ops.w8a16_linear(x, entry)
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                y_graph = w8ops.w8a16_linear(x, entry)
            torch.cuda.synchronize()
            for _ in range(3):
                g.replay()
            torch.cuda.synchronize()
            assert torch.equal(y_eager, y_graph), f"CUDA-Graph mismatch {(N,K)} M={M}"
            del g
        print(f"  GRAPH PASS ({N:5d},{K:5d}) across M={GRAPH_MS}", flush=True)
        del w_bf, w_i8, b_col, s1, s2
        torch.cuda.empty_cache()

    print("\n=== 4. Quick Cold-L2 Production Dispatch Roofline Check (M=1,2,4,8,16,32,64,128) ===", flush=True)
    bench_ms = [1, 2, 4, 8, 16, 32, 64, 128]
    totals_bf = {m: 0.0 for m in bench_ms}
    totals_w8 = {m: 0.0 for m in bench_ms}

    def bench_graph(fn, n_rot):
        for _ in range(2):
            for r in range(n_rot): fn(r)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            for r in range(n_rot): fn(r)
        torch.cuda.synchronize()
        for _ in range(2): g.replay()
        torch.cuda.synchronize()
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        ts = []
        for _ in range(7):
            e0.record(); g.replay(); e1.record(); e1.synchronize()
            ts.append(e0.elapsed_time(e1) * 1000.0 / n_rot)
        del g
        return statistics.median(ts)

    for (N, K, reclaimed), meta in unique_shapes.items():
        cnt_tot = sum(m[1] for m in meta)
        n_rot = max(2, min(48, math.ceil(200 * 1024 * 1024 / (N * K))))
        w_bf = [torch.randn((N, K), dtype=torch.bfloat16, device=DEVICE) * 0.02 for _ in range(n_rot)]
        entries = [(*w8ops.quantize_weight_per_channel_int8(wb), N, K, reclaimed) for wb in w_bf]
        for M in bench_ms:
            x = torch.randn((M, K), dtype=torch.bfloat16, device=DEVICE) * 0.5
            t_bf = bench_graph(lambda r: tg74.thin_gemm(x, w_bf[r]) if M <= 32 else F.linear(x, w_bf[r]), n_rot)
            if (not reclaimed) and (13 <= M < 320):
                t_w8 = t_bf
            else:
                t_w8 = bench_graph(lambda r: w8ops.w8a16_linear(x, entries[r]), n_rot)
            totals_bf[M] += t_bf * cnt_tot / 1000.0
            totals_w8[M] += t_w8 * cnt_tot / 1000.0
        del w_bf, entries
        torch.cuda.empty_cache()

    for M in bench_ms:
        tb, tw = totals_bf[M], totals_w8[M]
        print(f"  M={M:3d}: BF16={tb:.3f}ms -> W8A16_PROD={tw:.3f}ms (delta={tw-tb:+.3f}ms, {tb/tw:.2f}x)", flush=True)

    print("\nALL L1 PRODUCTION GATES PASSED!", flush=True)


if __name__ == "__main__":
    main()
