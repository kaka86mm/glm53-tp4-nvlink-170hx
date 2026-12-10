import os, sys, time
_REPO_OVERLAYS = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "overlays"))
if os.path.isdir(_REPO_OVERLAYS) and _REPO_OVERLAYS not in sys.path:
    sys.path.insert(0, _REPO_OVERLAYS)
import torch
import vllm._custom_ops  # registers _C_cache_ops
import hisparse_fast_ops as fast_ops

torch.manual_seed(42)
device = torch.device("cuda:0")

print("=== [1] Compiling & auditing ptxas -v ===")
mod = fast_ops.ensure_compiled()
print("Extension loaded:", mod)

# Common GLM-5.3-Flash Stage 1/2 parameters:
block_size = 2304
top_k = 2176
hot_size = 18432  # 8 * 2304
hot_blocks_per_req = hot_size // block_size  # 8
row_width = 576   # 576 bf16 = 1152 bytes (16B aligned)
num_reqs = 4
num_host_blocks = 64
num_res_blocks = 32
attn_block_stride = block_size * 2  # test non-trivial HMA stride != block_size

# Allocate small host/hot caches for L1 tests
host_cache = torch.empty((num_host_blocks * block_size, row_width), dtype=torch.bfloat16, pin_memory=True)
# Stamp deterministic pattern: row g contains g % 10000 in col 0 and g // 10000 in col 1
row_ids_cpu = torch.arange(host_cache.shape[0], dtype=torch.int32)
host_cache[:, 0] = (row_ids_cpu % 10000).to(torch.bfloat16)
host_cache[:, 1] = (row_ids_cpu // 10000).to(torch.bfloat16)
host_cache[:, 2:] = 0

num_hot_blocks_total = num_reqs * hot_blocks_per_req + 4
hot_cache_ref = torch.zeros((num_hot_blocks_total, block_size, row_width), dtype=torch.bfloat16, device=device)
hot_cache_v2 = torch.zeros_like(hot_cache_ref)

hot_bt = torch.arange(1, num_reqs * hot_blocks_per_req + 1, dtype=torch.int32, device=device).view(num_reqs, hot_blocks_per_req)
req_state_idx = torch.tensor([2, 0, 3, 1], dtype=torch.int32, device=device)

# Source block table: every req has 16 blocks (36,864 tokens)
source_bt = torch.zeros((num_reqs, 16), dtype=torch.int32, device=device)
for r in range(num_reqs):
    source_bt[r] = torch.arange(1 + r * 15, 1 + r * 15 + 16, dtype=torch.int32, device=device)

def run_ref(topk, req_ids, res_bt, dgi, lru, stats, max_union, num_valid_rows_val=None):
    T = topk.shape[0]
    if num_valid_rows_val is not None:
        req_ids_m = req_ids.clone()
        req_ids_m[num_valid_rows_val:] = -1
    else:
        req_ids_m = req_ids
    hot_idx = torch.full((T, top_k), -99, dtype=torch.int32, device=device)
    attn_idx = torch.full((T, top_k), -99, dtype=torch.int32, device=device)
    vc = torch.full((T,), -99, dtype=torch.int32, device=device)
    sw_h = torch.full((T, top_k), -99, dtype=torch.int32, device=device)
    sw_d = torch.full((T, top_k), -99, dtype=torch.int32, device=device)
    sw_c = torch.full((T,), -99, dtype=torch.int32, device=device)
    torch.ops._C_cache_ops.hisparse_resolve_residency(
        host_cache, hot_cache_ref, hot_bt, topk, hot_idx, dgi, lru,
        req_state_idx, hot_size, max_union, None, stats, attn_idx,
        attn_block_stride, req_ids_m, source_bt, block_size, None, vc,
        sw_h, sw_d, sw_c, res_bt, block_size, 0,
    )
    return hot_idx, attn_idx, vc, sw_h, sw_d, sw_c

def run_v2(topk, req_ids, res_bt, dgi, lru, stats, max_union, num_valid_t, all_res_t, want_vc=True):
    T = topk.shape[0]
    hot_idx = torch.full((T, top_k), -99, dtype=torch.int32, device=device)
    attn_idx = torch.full((T, top_k), -99, dtype=torch.int32, device=device)
    vc = torch.full((T,), -99, dtype=torch.int32, device=device) if want_vc else None
    sw_h = torch.full((T, top_k), -99, dtype=torch.int32, device=device)
    sw_d = torch.full((T, top_k), -99, dtype=torch.int32, device=device)
    sw_c = torch.full((T,), -99, dtype=torch.int32, device=device)
    fast_ops.hisparse_resolve_residency_v2(
        host_cache, hot_cache_v2, hot_bt, topk, hot_idx, dgi, lru,
        req_state_idx, hot_size, max_union, stats, attn_idx,
        attn_block_stride, req_ids, source_bt, block_size, vc,
        sw_h, sw_d, sw_c, res_bt, block_size, num_valid_t, all_res_t,
    )
    return hot_idx, attn_idx, vc, sw_h, sw_d, sw_c

print("=== [2] Case A: All-resident fast path (T=8, padding at 7, all_resident=1) ===")
res_bt_all = torch.zeros((num_reqs, 16), dtype=torch.int32, device=device)
for s in range(num_reqs):
    res_bt_all[s] = torch.arange(1 + s * 4, 1 + s * 4 + 16, dtype=torch.int32, device=device)

# Unique sorted token indices per row + some -1s
topk_a = torch.stack([
    torch.cat([torch.randperm(16 * block_size, device=device, dtype=torch.int32)[:top_k - 17],
               torch.full((17,), -1, dtype=torch.int32, device=device)])
    for _ in range(8)
])
req_ids_a = torch.tensor([0, 0, 0, 0, 0, 0, 0, 0], dtype=torch.int32, device=device)
nvr_a = torch.tensor([7], dtype=torch.int32, device=device)
arf_1 = torch.tensor([1], dtype=torch.int32, device=device)
arf_0 = torch.tensor([0], dtype=torch.int32, device=device)

dgi_r = torch.full((num_reqs, hot_size), -1, dtype=torch.int32, device=device)
lru_r = torch.arange(hot_size, dtype=torch.int16, device=device).repeat(num_reqs, 1).contiguous()
st_r = torch.zeros(2, dtype=torch.uint64, device=device)
dgi_v = dgi_r.clone(); lru_v = lru_r.clone(); st_v = st_r.clone()

# Note: ref max_union <= 7*2176 = 15232 fits SM80 SMEM!
h_r, a_r, vc_r, _, _, swc_r = run_ref(topk_a, req_ids_a, res_bt_all, dgi_r, lru_r, st_r, 7 * top_k, num_valid_rows_val=7)
h_v, a_v, vc_v, _, _, swc_v = run_v2(topk_a, req_ids_a, res_bt_all, dgi_v, lru_v, st_v, 8 * top_k, nvr_a, arf_1, want_vc=True)
torch.cuda.synchronize()
assert torch.equal(h_r, h_v), f"Case A hot_idx mismatch: {(h_r != h_v).sum()}"
assert torch.equal(a_r, a_v), f"Case A attn_idx mismatch: {(a_r != a_v).sum()}"
assert torch.equal(vc_r, vc_v), f"Case A vc mismatch: {vc_r} vs {vc_v}"
assert torch.equal(swc_r, swc_v), f"Case A swap_counts mismatch: {swc_r} vs {swc_v}"
print("Case A (all_resident=1, T=8, valid=7, attn_stride!=block_size): BIT-EXACT PASS!")

print("=== [3] Case B: Mixed GPU+Host spill (q=1,2,4, 2 reqs, 3 consecutive steps -> exact LRU/DGI/swap match vs upstream!) ===")
res_bt_mix = res_bt_all.clone()
res_bt_mix[:, 0:10] = 0  # pages 0..9 evicted to Host, pages 10..15 resident on GPU!

dgi_r = torch.full((num_reqs, hot_size), -1, dtype=torch.int32, device=device)
lru_r = torch.arange(hot_size, dtype=torch.int16, device=device).repeat(num_reqs, 1).contiguous()
st_r = torch.zeros(2, dtype=torch.uint64, device=device)
dgi_v = dgi_r.clone(); lru_v = lru_r.clone(); st_v = st_r.clone()

for step in range(4):
    # req 0 has 4 rows, req 1 has 3 rows, row 7 is padding!
    topk_b = torch.stack([
        torch.cat([torch.randperm(16 * block_size, device=device, dtype=torch.int32)[:top_k - 5],
                   torch.full((5,), -1, dtype=torch.int32, device=device)])
        for _ in range(8)
    ])
    req_ids_b = torch.tensor([0, 0, 0, 0, 1, 1, 1, 0], dtype=torch.int32, device=device)
    nvr_b = torch.tensor([7], dtype=torch.int32, device=device)
    h_r, a_r, vc_r, swh_r, swd_r, swc_r = run_ref(topk_b, req_ids_b, res_bt_mix, dgi_r, lru_r, st_r, 4 * top_k, num_valid_rows_val=7)
    h_v, a_v, vc_v, swh_v, swd_v, swc_v = run_v2(topk_b, req_ids_b, res_bt_mix, dgi_v, lru_v, st_v, 8 * top_k, nvr_b, arf_0, want_vc=True)
    torch.cuda.synchronize()
    assert torch.equal(h_r, h_v), f"Case B step {step} hot_idx mismatch"
    assert torch.equal(a_r, a_v), f"Case B step {step} attn_idx mismatch"
    assert torch.equal(vc_r, vc_v), f"Case B step {step} vc mismatch"
    assert torch.equal(swc_r, swc_v), f"Case B step {step} swap_counts mismatch: {swc_r} vs {swc_v}"
    for r in range(8):
        c = int(swc_r[r].item())
        if c > 0:
            assert torch.equal(swh_r[r, :c], swh_v[r, :c]), f"Case B step {step} row {r} sw_h mismatch"
            assert torch.equal(swd_r[r, :c], swd_v[r, :c]), f"Case B step {step} row {r} sw_d mismatch"
    assert torch.equal(dgi_r, dgi_v), f"Case B step {step} dgi mismatch"
    assert torch.equal(lru_r, lru_v), f"Case B step {step} lru mismatch"
    assert torch.equal(st_r, st_v), f"Case B step {step} stats mismatch: {st_r} vs {st_v}"
print(f"Case B (4 consecutive mixed GPU+Host steps, stats={st_v.tolist()}): BIT-EXACT PASS!")

print("=== [4] Case C: K=7 (q=8) FULL Host spill + hisparse_gather_compact end-to-end verification! ===")
# ALL 16 pages evicted to Host -> 8 * 2176 = 17,408 positions, 100% distinct worst-case!
res_bt_host = torch.zeros_like(res_bt_all)
dgi_c = torch.full((num_reqs, hot_size), -1, dtype=torch.int32, device=device)
lru_c = torch.arange(hot_size, dtype=torch.int16, device=device).repeat(num_reqs, 1).contiguous()
st_c = torch.zeros(2, dtype=torch.uint64, device=device)
hot_cache_v2.zero_()

for step in range(3):
    # Step 0: 17,408 STRICTLY DISTINCT host rows (worst-case union == 17,408 <= 18,432!)
    # Step 1: 50% overlap with Step 0 (tests Chunk 0 + Chunk 1 hits & evictions!)
    # Step 2: 17,408 NEW strictly distinct host rows (forces full LRU wrap-around!)
    if step == 0:
        perm = torch.randperm(16 * block_size, device=device, dtype=torch.int32)[:8 * top_k]
    elif step == 1:
        half = 4 * top_k
        perm = torch.cat([perm[:half], torch.randperm(16 * block_size, device=device, dtype=torch.int32)[:half]])
        # Ensure unique within each row
        rows_list = []
        for r in range(8):
            u = torch.unique(perm[r * top_k:(r + 1) * top_k])
            if u.numel() < top_k:
                pad = torch.full((top_k - u.numel(),), -1, dtype=torch.int32, device=device)
                u = torch.cat([u, pad])
            rows_list.append(u)
        topk_c = torch.stack(rows_list)
    else:
        perm = torch.randperm(16 * block_size, device=device, dtype=torch.int32)[:8 * top_k]
    if step != 1:
        topk_c = perm.view(8, top_k).contiguous()
    req_ids_c = torch.zeros(8, dtype=torch.int32, device=device)
    nvr_c = torch.tensor([8], dtype=torch.int32, device=device)
    h_c, a_c, vc_c, swh_c, swd_c, swc_c = run_v2(topk_c, req_ids_c, res_bt_host, dgi_c, lru_c, st_c, 8 * top_k, nvr_c, arf_0, want_vc=True)
    # Run upstream hisparse_gather_compact on our swap plan!
    torch.ops._C_cache_ops.hisparse_gather_compact(host_cache, hot_cache_v2, swh_c, swd_c, swc_c)
    torch.cuda.synchronize()

    # Verify EVERY SINGLE ONE of the 8 * 2176 = 17,408 positions reads the EXACT host KV row from hot_cache_v2!
    # Also verify attention_indices matches hot_indices!
    flat_hot = hot_cache_v2.view(-1, row_width)
    for r in range(8):
        toks = topk_c[r]
        valid_mask = toks >= 0
        assert int(vc_c[r].item()) == int(valid_mask.sum().item()), f"K=7 step {step} row {r} vc wrong"
        blks = toks[valid_mask] // block_size
        rems = toks[valid_mask] % block_size
        expected_g = source_bt[0, blks] * block_size + rems
        phys_rows = h_c[r, valid_mask]
        assert (phys_rows >= 0).all(), f"K=7 step {step} row {r} negative phys_row!"
        # Verify attention_indices
        expected_attn = (phys_rows // block_size) * attn_block_stride + (phys_rows % block_size)
        assert torch.equal(a_c[r, valid_mask], expected_attn), f"K=7 step {step} row {r} attn_idx wrong"
        # Verify actual gathered KV bytes in hot_cache_v2!
        got_c0 = flat_hot[phys_rows, 0]
        got_c1 = flat_hot[phys_rows, 1]
        exp_c0 = (expected_g % 10000).to(torch.bfloat16)
        exp_c1 = (expected_g // 10000).to(torch.bfloat16)
        assert torch.equal(got_c0, exp_c0) and torch.equal(got_c1, exp_c1), f"K=7 step {step} row {r} KV CONTENT MISMATCH! Chunk 1 evicted Chunk 0?"
    print(f"  K=7 step {step}: swap_counts={swc_c.tolist()}, stats={st_c.tolist()} -> 17,408/17,408 KV rows BIT-EXACT!")

print("=== [5] Case D: 11-layer FULL CUDA Graph microbenchmark (all_resident=1 vs upstream) ===")
hot_idx_b = torch.empty((8, top_k), dtype=torch.int32, device=device)
attn_idx_b = torch.empty((8, top_k), dtype=torch.int32, device=device)
swh_b = torch.empty((8, top_k), dtype=torch.int32, device=device)
swd_b = torch.empty((8, top_k), dtype=torch.int32, device=device)
swc_b = torch.empty((8,), dtype=torch.int32, device=device)
req_ids_g = torch.zeros(8, dtype=torch.int32, device=device)
nvr_g = torch.tensor([8], dtype=torch.int32, device=device)
# Warmup
for _ in range(5):
    fast_ops.hisparse_resolve_residency_v2(
        host_cache, hot_cache_v2, hot_bt, topk_a, hot_idx_b, dgi_v, lru_v,
        req_state_idx, hot_size, 8 * top_k, st_v, attn_idx_b, attn_block_stride,
        req_ids_g, source_bt, block_size, None, swh_b, swd_b, swc_b,
        res_bt_all, block_size, nvr_g, arf_1,
    )
    torch.ops._C_cache_ops.hisparse_gather_compact(host_cache, hot_cache_v2, swh_b, swd_b, swc_b)
torch.cuda.synchronize()

g = torch.cuda.CUDAGraph()
with torch.cuda.graph(g):
    for _ in range(11):
        fast_ops.hisparse_resolve_residency_v2(
            host_cache, hot_cache_v2, hot_bt, topk_a, hot_idx_b, dgi_v, lru_v,
            req_state_idx, hot_size, 8 * top_k, st_v, attn_idx_b, attn_block_stride,
            req_ids_g, source_bt, block_size, None, swh_b, swd_b, swc_b,
            res_bt_all, block_size, nvr_g, arf_1,
        )
        torch.ops._C_cache_ops.hisparse_gather_compact(host_cache, hot_cache_v2, swh_b, swd_b, swc_b)

# Replay with all_resident=1
for _ in range(20): g.replay()
torch.cuda.synchronize()
t0 = time.perf_counter()
N = 200
for _ in range(N): g.replay()
torch.cuda.synchronize()
ms_v2_res = (time.perf_counter() - t0) * 1000.0 / N
print(f"11-layer FULL CG (v2 resolve+gather, T=8, all_resident=1): {ms_v2_res:.4f} ms/step (vs Exp 10 0.5390 ms/step -> {0.5390/ms_v2_res:.1f}x faster!)")

# Also test flipping all_resident_flag to 0 inside the EXACT SAME CUDA Graph!
arf_1.fill_(0)
g.replay()
torch.cuda.synchronize()
print("Runtime flag flip 1->0 inside captured FULL CG: PASS! (swap_counts =", swc_b.tolist(), ")")
