import os, sys, time
import torch
from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first

_REPO_OVERLAYS = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "overlays"))
if os.path.isdir(_REPO_OVERLAYS) and _REPO_OVERLAYS not in sys.path:
    sys.path.insert(0, _REPO_OVERLAYS)
import recover as rec

torch.manual_seed(123)
device = torch.device("cuda:0")
dim_first = is_conv_state_dim_first()
print("is_conv_state_dim_first:", dim_first)

G = 17
L_per_g = 2
L_total = G * L_per_g
num_blocks = 16
H = rec.HEADS
D = rec.HEAD_DIM
WS_T = rec.WS_T
conv_dim = 4096
conv_hist = 3
spec_q = 8
max_seqs = 32
block_size = 2304
conv_len = conv_hist + spec_q - 1  # 10

class FakeLayer:
    def __init__(self, idx, pool, conv, state):
        self._kda_recover_index = idx
        self._kda_recover_pool = pool
        self.kv_cache = (conv, state)

class FakeBuilderRecover:
    def __init__(self, ctx, fold=None, fold_group=-1):
        self._ctx = ctx
        self.fold = fold
        self.fold_group = fold_group
    def get_context(self):
        return self._ctx

def run_test(use_fold: bool):
    pool = torch.randn(L_total, 3, max_seqs, WS_T, H, D, dtype=torch.float32, device=device)
    pool[:, 2].sigmoid_()

    convs_ref, states_ref = [], []
    convs_mut, states_mut = [], []
    ctxs_ref, ctxs_mut = [], []
    conv_shape = (num_blocks, conv_dim, conv_len) if dim_first else (num_blocks, conv_len, conv_dim)
    for g in range(G):
        c_layers_r, c_layers_m = [], []
        for j in range(L_per_g):
            idx = g * L_per_g + j
            conv = torch.randn(conv_shape, dtype=torch.bfloat16, device=device)
            state = torch.randn(num_blocks, H, D, D, dtype=torch.float32, device=device)
            c_layers_r.append(FakeLayer(idx, pool, conv.clone(), state.clone()))
            c_layers_m.append(FakeLayer(idx, pool, conv.clone(), state.clone()))
        ctxs_ref.append(rec.KDARecoverCommitContext.create(c_layers_r, spec_query_len=spec_q, max_num_reqs=max_seqs))
        ctxs_mut.append(rec.KDARecoverCommitContext.create(c_layers_m, spec_query_len=spec_q, max_num_reqs=max_seqs))
        convs_ref.extend(l.kv_cache[0] for l in c_layers_r)
        states_ref.extend(l.kv_cache[1] for l in c_layers_r)
        convs_mut.extend(l.kv_cache[0] for l in c_layers_m)
        states_mut.extend(l.kv_cache[1] for l in c_layers_m)

    fold_ref = rec.FoldState(device, max_seqs, max_seqs * spec_q) if use_fold else None
    fold_mut = rec.FoldState(device, max_seqs, max_seqs * spec_q) if use_fold else None
    if use_fold:
        slots = torch.tensor([3, 7, 1, 15, 0, 12], dtype=torch.int32, device=device)
        fold_ref.record_rows[:6].copy_(slots)
        fold_mut.record_rows[:6].copy_(slots)

    builders_ref = [FakeBuilderRecover(ctxs_ref[g], fold_ref, g if use_fold else -1) for g in range(G)]
    builders_mut = [FakeBuilderRecover(ctxs_mut[g], fold_mut, g if use_fold else -1) for g in range(G)]
    rec._MultiGroupKDACommitter._cache.clear()

    batch = 6
    num_accepted = torch.tensor([5, 6, 4, 3, 0, 7], dtype=torch.int32, device=device)
    qsl = torch.tensor([0, 8, 16, 24, 32, 40, 48], dtype=torch.int32, device=device)
    num_computed = torch.tensor([100, 2301, 2300, 2299, 500, 100], dtype=torch.int32, device=device)

    step_ref, step_mut = [], []
    for g in range(G):
        bt = torch.zeros((batch, 4), dtype=torch.int32, device=device)
        for r in range(batch):
            bt[r, 0] = 1 + (r * 3 + g) % (num_blocks - 3)
            bt[r, 1] = 1 + (r * 3 + g + 1) % (num_blocks - 3)
            bt[r, 2] = 1 + (r * 3 + g + 2) % (num_blocks - 3)
        si_full = torch.zeros((batch, spec_q), dtype=torch.int32, device=device)
        si_full[:, 0] = bt[:, 0]
        si_full[5, 0] = 0
        si = si_full[:, 0]

        cm = rec.KDARecoverCommitMetadata(
            state_indices=si, query_start_loc=qsl, request_indices=None,
            block_table=bt, num_computed_tokens=num_computed, block_size=block_size,
        )
        step_ref.append(rec.Glm5KDARecoverMetadata(
            num_prefills=0, num_prefill_tokens=0, num_decodes=0, num_decode_tokens=0,
            num_spec_decodes=batch, num_spec_decode_tokens=48, num_actual_tokens=48,
            recover_commit=cm, recover_context=builders_ref[g],
        ))
        step_mut.append(rec.Glm5KDARecoverMetadata(
            num_prefills=0, num_prefill_tokens=0, num_decodes=0, num_decode_tokens=0,
            num_spec_decodes=batch, num_spec_decode_tokens=48, num_actual_tokens=48,
            recover_commit=cm, recover_context=builders_mut[g],
        ))

    pp_ref = [md.commit_recoverssm_state(num_accepted) for md in step_ref]
    handled, pp_mut = rec.commit_recoverssm_multi_group(step_mut, num_accepted)
    torch.cuda.synchronize()

    assert handled is True
    assert pp_mut is not None and pp_ref[0] is not None
    assert torch.equal(pp_mut.commit_lens, pp_ref[0].commit_lens)
    for l in range(L_total):
        assert torch.equal(convs_ref[l], convs_mut[l]), f"layer {l} conv mismatch"
        assert torch.equal(states_ref[l], states_mut[l]), f"layer {l} state mismatch"
    if use_fold:
        assert torch.equal(fold_ref.pend[:G], fold_mut.pend[:G]), "fold pend mismatch"
        assert torch.equal(fold_ref.src[:G], fold_mut.src[:G]), "fold src mismatch"

    # Microbenchmark 17-group per-group loop vs 17-group fused committer!
    for _ in range(10):
        for md in step_ref: md.commit_recoverssm_state(num_accepted)
        rec.commit_recoverssm_multi_group(step_mut, num_accepted)
    torch.cuda.synchronize()
    N = 100
    t0 = time.perf_counter()
    for _ in range(N):
        for md in step_ref: md.commit_recoverssm_state(num_accepted)
    torch.cuda.synchronize()
    ms_ref = (time.perf_counter() - t0) * 1000.0 / N
    t0 = time.perf_counter()
    for _ in range(N):
        rec.commit_recoverssm_multi_group(step_mut, num_accepted)
    torch.cuda.synchronize()
    ms_mut = (time.perf_counter() - t0) * 1000.0 / N
    print(f"Multi-group KDA commit (G={G}, L={L_total}, fold={use_fold}): BIT-EXACT PASS! ref={ms_ref:.3f} ms vs fused={ms_mut:.3f} ms ({ms_ref/ms_mut:.1f}x faster)")

run_test(use_fold=False)
run_test(use_fold=True)
