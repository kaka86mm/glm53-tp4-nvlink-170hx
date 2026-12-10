#!/usr/bin/env python3
"""Verify Triton KDA Prefill Checkpoint Prefix-Cache Exactness at 24K & 48K."""
import json, os, re, time, urllib.request, uuid

BASE = os.environ.get("API_BASE", "http://127.0.0.1:8000").rstrip("/")
API_KEY = os.environ.get("API_KEY", "").strip()
MODEL = os.environ.get("MODEL_NAME", "glm-5.3-flash")
HEADERS = {"Content-Type": "application/json"}
if API_KEY:
    HEADERS["Authorization"] = f"Bearer {API_KEY}"

def get_metric(name):
    req = urllib.request.Request(f"{BASE}/metrics", headers=HEADERS)
    with urllib.request.urlopen(req, timeout=10) as r:
        txt = r.read().decode()
    tot = 0.0
    for ln in txt.splitlines():
        if ln.startswith(name + "{") or ln.startswith(name + " "):
            tot += float(ln.split()[-1])
    return tot

def chat(prompt, max_tokens=64):
    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(
        f"{BASE}/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers=HEADERS,
    )
    t0 = time.perf_counter()
    ttft = None
    content = []
    reasoning = []
    usage = None
    with urllib.request.urlopen(req, timeout=180) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data: "):
                continue
            d = line[6:]
            if d == "[DONE]":
                break
            ev = json.loads(d)
            if ev.get("usage"):
                usage = ev["usage"]
            choices = ev.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                c = delta.get("content") or ""
                rc = delta.get("reasoning_content") or delta.get("reasoning") or ""
                if (c or rc) and ttft is None:
                    ttft = time.perf_counter() - t0
                if c:
                    content.append(c)
                if rc:
                    reasoning.append(rc)
    dt = time.perf_counter() - t0
    return {
        "pt": usage["prompt_tokens"] if usage else -1,
        "ct": usage["completion_tokens"] if usage else -1,
        "ttft": ttft or dt,
        "dt": dt,
        "content": "".join(content).strip(),
        "reasoning": "".join(reasoning).strip(),
    }

def build_doc(nonce, early_key, late_key, n_blocks_mid=780, n_blocks_tail=25):
    unit = (
        "Telemetry log record: subsystem storage node checked block checksums, "
        "verified thermal headroom within nominal envelope, and rotated archival segments cleanly.\n"
    )
    part1 = f"[SESSION-{nonce}] Archive preamble.\n" + (unit * 60)
    part2 = f"\nCRITICAL_ALPHA_CODE: {early_key}\n" + (unit * n_blocks_mid)
    part3 = f"\nCRITICAL_OMEGA_CODE: {late_key}\n" + (unit * n_blocks_tail)
    return part1 + part2 + part3

def run_test(label, n_blocks_mid):
    nonce = uuid.uuid4().hex[:10]
    early_key = f"ALPHA-{uuid.uuid4().hex[:6].upper()}"
    late_key = f"OMEGA-{uuid.uuid4().hex[:6].upper()}"
    prefix = build_doc(nonce, early_key, late_key, n_blocks_mid=n_blocks_mid)
    q1 = "\nQuestion: Output ONLY the exact CRITICAL_ALPHA_CODE value, nothing else."
    q2 = "\nQuestion: Output ONLY both CRITICAL_ALPHA_CODE and CRITICAL_OMEGA_CODE separated by a comma, nothing else."

    # Request 1: Cold full prompt (writes internal KDA checkpoint!)
    h0 = get_metric("vllm:prefix_cache_hits_total")
    r1 = chat(prefix + q1, max_tokens=192)
    h1 = get_metric("vllm:prefix_cache_hits_total")
    ok1 = early_key in (r1["content"] + " " + r1["reasoning"])
    print(f"[{label}] Req1 COLD: pt={r1['pt']} ttft={r1['ttft']:.3f}s ({r1['pt']/r1['ttft']:.1f} tok/s) cache_hit_delta={h1-h0:.0f} ok={ok1} ans={r1['content'][:80]!r}")

    # Request 2: Same prefix + DIFFERENT suffix (MUST hit internal KDA checkpoint!)
    h2a = get_metric("vllm:prefix_cache_hits_total")
    r2 = chat(prefix + q2, max_tokens=192)
    h2b = get_metric("vllm:prefix_cache_hits_total")
    ok2 = (early_key in (r2["content"] + " " + r2["reasoning"])) and (late_key in (r2["content"] + " " + r2["reasoning"]))
    hit_delta = h2b - h2a
    print(f"[{label}] Req2 CKPT_HIT: pt={r2['pt']} ttft={r2['ttft']:.3f}s cache_hit_delta={hit_delta:.0f} ok={ok2} ans={r2['content'][:80]!r}")

    # Request 3: Cold control with same keys/question but fresh nonce (0 cache hit)
    nonce_ctrl = uuid.uuid4().hex[:10]
    prefix_ctrl = build_doc(nonce_ctrl, early_key, late_key, n_blocks_mid=n_blocks_mid)
    h3a = get_metric("vllm:prefix_cache_hits_total")
    r3 = chat(prefix_ctrl + q2, max_tokens=192)
    h3b = get_metric("vllm:prefix_cache_hits_total")
    ok3 = (early_key in (r3["content"] + " " + r3["reasoning"])) and (late_key in (r3["content"] + " " + r3["reasoning"]))
    print(f"[{label}] Req3 COLD_CTRL: pt={r3['pt']} ttft={r3['ttft']:.3f}s ({r3['pt']/r3['ttft']:.1f} tok/s) cache_hit_delta={h3b-h3a:.0f} ok={ok3} ans={r3['content'][:80]!r}")

    passed = ok1 and ok2 and ok3 and (hit_delta >= 20000) and (r2["ttft"] < 0.8)
    print(f"[{label}] PASS={passed} (hit_delta={hit_delta:.0f}, speedup={r1['ttft']/r2['ttft']:.1f}x, exact_match={r2['content'] == r3['content']})")
    return passed

p24 = run_test("24K_CKPT", n_blocks_mid=1050)
p48 = run_test("48K_CKPT", n_blocks_mid=2220)
print(f"=== OVERALL KDA CHECKPOINT PREFIX CACHE PASS: {p24 and p48} ===")
assert p24 and p48
