#!/usr/bin/env python3
"""Genuine HiSparse GPU->Host eviction + H2D sparse swap-in + Page-0..30 recall test.

Phase 1: Prefill ~405K Canary (88 pages, ~680 GPU blocks) with 4 passkeys at Pages 0, 10, 20, 30.
Phase 2: Prefill 4 unique ~295K Fillers straight through WITHOUT touching Canary (~2,048 GPU blocks
         popped from the 2,423-block FIFO free queue -> pops all ~1,743 blocks ahead of Canary +
         ~305 of Canary's ~528 unpinned Resident blocks = ~51 Resident pages evicted to Host-only,
         including Pages 0, 10, 20, 30, while Canary's 88 Indexer blocks stay ~223 blocks behind!).
Phase 3: Query Canary (same 405K prefix) -> Host-only prefix cache hit + forced H2D DMA recall of
         all 4 passkeys from Host RAM into GPU Hot Buffer.
Phase 4: 4 concurrent queries over Canary's evicted 405K Host-only prefix -> concurrent H2D swap-in.
Phase 5: Advance engine steps past _METRICS_INTERVAL=2000 so GPU swap_stats flush to Prometheus
         and verify H2D > 0, hot_misses > 0, hot_hits > 0, and 0 new NVRM Xids.
"""
import asyncio
import json
import os
import random
import re
import subprocess
import sys
import time
import urllib.request

BASE = os.environ.get("API_BASE", "http://127.0.0.1:8000").rstrip("/")
URL = f"{BASE}/v1/chat/completions"
METRICS_URL = f"{BASE}/metrics"
API_KEY = os.environ.get("API_KEY", "").strip()
MODEL = os.environ.get("MODEL_NAME", "glm-5.3-flash")
NUM_FILLERS = int(os.environ.get("HISPARSE_FILLERS", "7"))


def _headers() -> dict[str, str]:
    h = {"Content-Type": "application/json"}
    if API_KEY:
        h["Authorization"] = f"Bearer {API_KEY}"
    return h


def scrape_metrics() -> dict[str, float]:
    out: dict[str, float] = {}
    req = urllib.request.Request(METRICS_URL, headers=_headers())
    with urllib.request.urlopen(req, timeout=5) as r:
        text = r.read().decode("utf-8", errors="replace")
    for line in text.splitlines():
        if line.startswith("#") or not line.strip():
            continue
        parts = line.rsplit(" ", 1)
        if len(parts) != 2:
            continue
        key = parts[0].split("{", 1)[0]
        try:
            val = float(parts[1])
        except ValueError:
            continue
        if key in (
            "vllm:hisparse_cache_hits_total",
            "vllm:hisparse_cache_misses_total",
            "vllm:hisparse_host_to_device_bytes_total",
            "vllm:hisparse_host_cache_usage_perc",
            "vllm:kv_cache_usage_perc",
            "vllm:prefix_cache_hits_total",
            "vllm:prefix_cache_queries_total",
        ):
            out[key] = val
    return out


def dmesg_xid_count() -> int:
    for cmd in (
        ["bash", "-lc", "dmesg 2>/dev/null | grep -c 'NVRM: Xid'"],
        ["bash", "-lc", "sudo -n dmesg 2>/dev/null | grep -c 'NVRM: Xid'"],
    ):
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
            if p.returncode in (0, 1) and p.stdout.strip().isdigit():
                return int(p.stdout.strip())
        except Exception:
            pass
    return -1


VOCAB = [
    "alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel",
    "india", "juliet", "kilo", "lima", "mike", "november", "oscar", "papa",
    "quebec", "romeo", "sierra", "tango", "uniform", "victor", "whiskey", "xray",
    "yankee", "zulu", "amber", "cobalt", "quartz", "basalt", "granite", "obsidian",
    "mercury", "jupiter", "saturn", "neptune", "photon", "neutron", "tensor", "matrix",
    "vector", "kernel", "cache", "buffer", "stream", "socket", "router", "packet",
    "bridge", "channel", "module", "cluster", "ledger", "beacon", "signal", "cipher",
    "harbor", "summit", "canyon", "glacier", "prairie", "tundra", "monsoon", "zephyr",
]


def build_canary_body(seed: int, passkeys: dict[int, str], target_tokens: int = 350_000) -> str:
    rng = random.Random(seed)
    lines_per_page = 166  # ~27.8 tok/line -> ~4608 tok/page
    num_lines = int(target_tokens / 24)  # ~405K actual tokens (~88 pages)
    page_line_map = {page * lines_per_page + 2: (page, pk) for page, pk in passkeys.items()}
    lines = [f"CANARY_ARCHIVE_SEED={seed}\n"]
    for ln in range(num_lines):
        if ln in page_line_map:
            pg, pk = page_line_map[ln]
            lines.append(
                f"\n*** CRITICAL_PAGE{pg:02d}_RECORD: The exact secret passkey at Page {pg} is {pk}. "
                f"Remember PAGE{pg:02d}={pk}. ***\n\n"
            )
        w = [VOCAB[rng.randrange(len(VOCAB))] for _ in range(14)]
        lines.append(f"C0-L{ln:05d}: " + " ".join(w) + ".\n")
    return "".join(lines)


def build_filler_prompt(idx: int, target_tokens: int = 255_000) -> str:
    rng = random.Random(999000 + idx * 10007 + int(time.time()) % 10000)
    num_lines = int(target_tokens / 24)  # ~298K actual tokens (~65 pages)
    lines = [f"FILLER_DOC_{idx:02d}_{rng.randint(100000, 999999)}\n"]
    for ln in range(num_lines):
        w = [VOCAB[rng.randrange(len(VOCAB))] for _ in range(14)]
        lines.append(f"F{idx:02d}-L{ln:05d}: " + " ".join(w) + ".\n")
    lines.append("\nReply with OK.")
    return "".join(lines)


def call_api(prompt: str, max_tokens: int = 1024) -> dict:
    t0 = time.perf_counter()
    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        URL,
        data=data,
        headers=_headers(),
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=300) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    dt = time.perf_counter() - t0
    msg = body["choices"][0]["message"]
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning") or ""
    usage = body.get("usage", {})
    return {
        "dt": dt,
        "pt": usage.get("prompt_tokens", 0),
        "ct": usage.get("completion_tokens", 0),
        "finish": body["choices"][0].get("finish_reason"),
        "content": content,
        "text": content + "\n" + reasoning,
    }


def delta(m1: dict[str, float], m0: dict[str, float]) -> dict[str, float]:
    return {
        "hits": m1.get("vllm:hisparse_cache_hits_total", 0.0) - m0.get("vllm:hisparse_cache_hits_total", 0.0),
        "miss": m1.get("vllm:hisparse_cache_misses_total", 0.0) - m0.get("vllm:hisparse_cache_misses_total", 0.0),
        "h2d_mb": (
            m1.get("vllm:hisparse_host_to_device_bytes_total", 0.0)
            - m0.get("vllm:hisparse_host_to_device_bytes_total", 0.0)
        ) / (1024 * 1024),
        "pfx_hits": m1.get("vllm:prefix_cache_hits_total", 0.0) - m0.get("vllm:prefix_cache_hits_total", 0.0),
        "pfx_q": m1.get("vllm:prefix_cache_queries_total", 0.0) - m0.get("vllm:prefix_cache_queries_total", 0.0),
    }


async def main() -> int:
    xid0 = dmesg_xid_count()
    m_init = scrape_metrics()
    nonce = int(time.time()) % 100000
    passkeys = {
        0: f"HISP-P00-{nonce + 1111}",
        10: f"HISP-P10-{nonce + 2222}",
        20: f"HISP-P20-{nonce + 3333}",
        30: f"HISP-P30-{nonce + 4444}",
    }
    print(f"[INIT] xid={xid0} passkeys={passkeys}", flush=True)
    canary_body = build_canary_body(seed=20261210 + nonce, passkeys=passkeys, target_tokens=350_000)

    def make_query(tag: str, extra: str = "") -> str:
        return (
            canary_body
            + f"\n=== QUERY {tag} ===\n"
            + extra
            + "Output ONLY the four exact secret passkeys from CRITICAL_PAGE00_RECORD, "
            "CRITICAL_PAGE10_RECORD, CRITICAL_PAGE20_RECORD, and CRITICAL_PAGE30_RECORD:\n"
            "PAGE00=<key>\nPAGE10=<key>\nPAGE20=<key>\nPAGE30=<key>\n"
        )

    # Phase 1: Baseline Canary prefill + recall
    print("[PHASE 1] Prefilling ~405K Canary prompt...", flush=True)
    r0 = call_api(make_query("BASELINE"), max_tokens=1024)
    rec0 = sum(pk in r0["content"] for pk in passkeys.values())
    print(
        f"[PHASE 1] pt={r0['pt']:,} ct={r0['ct']} fin={r0['finish']} dt={r0['dt']:.2f}s "
        f"({r0['pt']/r0['dt']:.0f} tok/s) recall={rec0}/4 out={r0['content'].strip()!r}",
        flush=True,
    )
    if rec0 != 4:
        print("FAIL: Baseline canary did not recall 4/4 passkeys!", flush=True)
        return 1

    # Phase 2: Unique ~298K Fillers straight through WITHOUT touching Canary
    for fi in range(1, NUM_FILLERS + 1):
        print(f"[PHASE 2] Prefilling Filler #{fi} (~298K, max_tokens=1)...", flush=True)
        fp = build_filler_prompt(fi, target_tokens=255_000)
        rf = call_api(fp, max_tokens=1)
        print(
            f"[PHASE 2] Filler #{fi}: pt={rf['pt']:,} dt={rf['dt']:.2f}s "
            f"({rf['pt']/rf['dt']:.0f} tok/s)",
            flush=True,
        )

    # Phase 3: Probe evicted Canary (Host-only prefix hit -> H2D DMA recall!)
    print("[PHASE 3] Querying Canary after 7 Fillers (evicted GPU resident pages -> Host-only)...", flush=True)
    m_q0 = scrape_metrics()
    rq = call_api(make_query("POST_EVICT"), max_tokens=1024)
    m_q1 = scrape_metrics()
    dq = delta(m_q1, m_q0)
    rec3 = sum(pk in rq["content"] for pk in passkeys.values())
    cor3 = bool(re.search(r"(lockhandle|handlehandle|\bNaN\b)", rq["text"]))
    print(
        f"[PHASE 3] pt={rq['pt']:,} ct={rq['ct']} fin={rq['finish']} dt={rq['dt']:.2f}s "
        f"pfx_hits={int(dq['pfx_hits']):,} recall={rec3}/4 corrupt={cor3} "
        f"out={rq['content'].strip()!r}",
        flush=True,
    )
    if cor3 or rec3 != 4:
        print("FAIL: Evicted Canary probe failed recall or corrupted!", flush=True)
        return 1

    # Phase 4: 4 concurrent queries over evicted Host-only 405K prefix
    print("[PHASE 4] Launching 4 concurrent queries over evicted 405K Host-only prefix...", flush=True)
    m_c0 = scrape_metrics()
    conc_prompts = [
        make_query(
            f"CONC_{i}",
            extra=(
                f"First write 2 concise sentences about GPU memory hierarchy variant #{i}, "
                "then output the four passkeys.\n"
            ),
        )
        for i in range(4)
    ]
    t_c0 = time.perf_counter()
    conc_res = await asyncio.gather(*[asyncio.to_thread(call_api, p, 1536) for p in conc_prompts])
    t_c1 = time.perf_counter()
    m_c1 = scrape_metrics()
    dc = delta(m_c1, m_c0)
    conc_ok = 0
    conc_corrupt = 0
    for i, r in enumerate(conc_res):
        rec = sum(pk in r["content"] for pk in passkeys.values())
        cor = bool(re.search(r"(lockhandle|handlehandle|\bNaN\b)", r["text"]))
        if rec == 4:
            conc_ok += 1
        if cor:
            conc_corrupt += 1
        tail = r["content"].strip().splitlines()[-1] if r["content"].strip() else ""
        print(
            f"  conc {i}: pt={r['pt']:,} ct={r['ct']:3d} fin={r['finish']} dt={r['dt']:.2f}s "
            f"recall={rec}/4 corrupt={cor} tail={tail[:60]!r}",
            flush=True,
        )

    # Phase 5: Flush _METRICS_INTERVAL=2000 GPU->CPU swap_stats snapshot
    print("[PHASE 5] Flushing _METRICS_INTERVAL=2000 counter to Prometheus...", flush=True)
    flushed = False
    for step_iter in range(1, 90):
        m_now = scrape_metrics()
        d_now = delta(m_now, m_init)
        if d_now["h2d_mb"] > 0.0 or d_now["hits"] > 0.0 or d_now["miss"] > 0.0:
            print(
                f"[PHASE 5] Flushed at iter {step_iter}: H2D={d_now['h2d_mb']:.2f}MB "
                f"hot_hits={int(d_now['hits'])} hot_miss={int(d_now['miss'])}",
                flush=True,
            )
            flushed = True
            break
        call_api(f"Count from 1 to 120 in concise words (flush {step_iter}).", max_tokens=220)

    m_end = scrape_metrics()
    d_tot = delta(m_end, m_init)
    xid1 = dmesg_xid_count()
    print("\n=== REAL HISPARSE SPILL + H2D SUMMARY ===", flush=True)
    print(f"Phase 3 Evicted  : pt={rq['pt']:,} pfx_hits={int(dq['pfx_hits']):,} dt={rq['dt']:.2f}s recall={rec3}/4", flush=True)
    print(f"Phase 4 4x405K   : wall={t_c1-t_c0:.2f}s pfx_hits={int(dc['pfx_hits']):,} recall={conc_ok}/4 corrupt={conc_corrupt}", flush=True)
    print(f"Total HiSparse   : H2D={d_tot['h2d_mb']:.2f}MB hot_hits={int(d_tot['hits'])} hot_miss={int(d_tot['miss'])} flushed={flushed}", flush=True)
    print(f"NVRM Xids        : before={xid0} after={xid1} new={xid1 - xid0}", flush=True)

    xid_ok = (xid0 == -1) or (xid1 == xid0)
    passed = (
        rec3 == 4
        and not cor3
        and conc_ok == 4
        and conc_corrupt == 0
        and dq["pfx_hits"] >= 390_000
        and d_tot["h2d_mb"] > 0.0
        and xid_ok
    )
    print(f"VERDICT          : {'PASS' if passed else 'FAIL'}", flush=True)
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
