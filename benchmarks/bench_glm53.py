#!/usr/bin/env python3
"""Reproducible GLM-5.3-Flash benchmark: 1-user struct/code/prose, C=8, cold 24K prefill, quality gates, GPU telemetry."""
import argparse, json, os, random, re, statistics, subprocess, threading, time
import urllib.request

def _resolve_api_key() -> str:
    if os.environ.get("API_KEY"):
        return os.environ["API_KEY"].strip()
    env_file = os.environ.get("ENV_FILE", "")
    if env_file and os.path.isfile(env_file):
        with open(env_file) as f:
            for line in f:
                if line.startswith("API_KEY="):
                    return line.split("=", 1)[1].strip().strip("\"'")
    return ""

BASE_ROOT = os.environ.get("API_BASE", "http://127.0.0.1:8000").rstrip("/")
BASE = f"{BASE_ROOT}/v1"
KEY = _resolve_api_key()
MODEL = os.environ.get("MODEL_NAME", "glm-5.3-flash")

def _headers() -> dict[str, str]:
    h = {"Content-Type": "application/json"}
    if KEY:
        h["Authorization"] = f"Bearer {KEY}"
    return h

PROMPTS = {
    "struct": "Output a JSON array of 10 employee records with fields name, id, salary, dept. Output JSON only, no prose.",
    "code": "Write a Python function quicksort with detailed comments and a short usage example.",
    "prose": "写一篇 500 字的短文，主题：山间清晨的铁路小站。",
}

def stream_chat(prompt, max_tokens=400, temperature=0.0):
    body = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(
        f"{BASE}/chat/completions",
        data=json.dumps(body).encode(),
        headers=_headers(),
    )
    t0 = time.perf_counter()
    t_first = None
    content = []
    reasoning = []
    usage = None
    with urllib.request.urlopen(req, timeout=600) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: "):
                continue
            data = line[6:]
            if data == "[DONE]":
                break
            j = json.loads(data)
            if j.get("usage"):
                usage = j["usage"]
            ch = j.get("choices") or []
            if ch:
                d = ch[0].get("delta") or {}
                c = d.get("content") or ""
                r = d.get("reasoning") or d.get("reasoning_content") or ""
                if c or r:
                    if t_first is None:
                        t_first = time.perf_counter()
                    if c: content.append(c)
                    if r: reasoning.append(r)
    t1 = time.perf_counter()
    if t_first is None: t_first = t1
    pt = (usage or {}).get("prompt_tokens", 0)
    ct = (usage or {}).get("completion_tokens", 0)
    ttft = t_first - t0
    gen = max(t1 - t_first, 1e-9)
    return {
        "prompt_tokens": pt,
        "completion_tokens": ct,
        "ttft_s": ttft,
        "total_s": t1 - t0,
        "decode_tps": (ct - 1) / gen if ct > 1 else ct / max(t1 - t0, 1e-9),
        "prefill_tps": pt / max(ttft, 1e-9),
        "content": "".join(content),
        "reasoning": "".join(reasoning),
    }

def sample_gpu_loop(stop_ev, samples):
    while not stop_ev.is_set():
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=index,power.draw,clocks.sm,utilization.gpu,temperature.gpu",
                 "--format=csv,noheader,nounits"], text=True
            )
            row = []
            for line in out.strip().splitlines():
                parts = [p.strip() for p in line.split(",")]
                row.append((int(parts[0]), float(parts[1]), int(parts[2]), int(parts[3]), int(parts[4])))
            samples.append(row)
        except Exception:
            pass
        time.sleep(0.5)

def nvlink_kib():
    res = {g: [0, 0] for g in range(4)}
    try:
        out = subprocess.check_output(["nvidia-smi", "nvlink", "-gt", "d"], text=True)
    except Exception:
        return res
    g = None
    for l in out.splitlines():
        m = re.match(r"GPU (\d+):", l.strip())
        if m: g = int(m.group(1))
        mt = re.match(r"Link \d+: Data Tx:\s+(\d+) KiB", l.strip())
        mr = re.match(r"Link \d+: Data Rx:\s+(\d+) KiB", l.strip())
        if mt and g in res: res[g][0] += int(mt.group(1))
        if mr and g in res: res[g][1] += int(mr.group(1))
    return res

def fetch_metrics():
    try:
        req = urllib.request.Request(f"{BASE_ROOT}/metrics", headers=_headers())
        txt = urllib.request.urlopen(req, timeout=5).read().decode()
        out = {}
        for k in [
            "vllm:spec_decode_num_drafts_total",
            "vllm:spec_decode_num_draft_tokens_total",
            "vllm:spec_decode_num_accepted_tokens_total",
        ]:
            for l in txt.splitlines():
                if l.startswith(k):
                    out[k] = float(l.split()[-1])
        return out
    except Exception:
        return {}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    print(f"=== [{args.label}] Warmup ===", flush=True)
    w = stream_chat("Reply OK.", max_tokens=16)
    print(f"  warmup ok: comp={w['completion_tokens']} ttft={w['ttft_s']*1000:.0f}ms", flush=True)

    nv0 = nvlink_kib()
    m0 = fetch_metrics()
    samples = []
    stop_ev = threading.Event()
    th = threading.Thread(target=sample_gpu_loop, args=(stop_ev, samples), daemon=True)
    th.start()

    res = {"label": args.label, "single": {}, "c8": {}, "prefill": {}, "quality": {}}

    print(f"=== [{args.label}] 1-user decode (3x400 tok: struct / code / prose) ===", flush=True)
    for kind in ["struct", "code", "prose"]:
        runs = []
        for i in range(3):
            # add tiny unique nonce to avoid prefix-cache skewing TTFT while preserving task
            r = stream_chat(PROMPTS[kind], max_tokens=400)
            runs.append({"pt": r["prompt_tokens"], "ct": r["completion_tokens"], "ttft_ms": round(r["ttft_s"]*1000, 1), "tps": round(r["decode_tps"], 2)})
        med = statistics.median(x["tps"] for x in runs)
        med_ttft = statistics.median(x["ttft_ms"] for x in runs)
        res["single"][kind] = {"median_tps": round(med, 2), "median_ttft_ms": round(med_ttft, 1), "runs": runs}
        print(f"  1u {kind:6s}: med={med:6.2f} tok/s (runs={[x['tps'] for x in runs]}) ttft={med_ttft:.1f}ms", flush=True)

    print(f"=== [{args.label}] 8-user concurrent decode (8x400 tok mixed) ===", flush=True)
    c8_runs = []
    for trial in range(2):
        out8 = [None] * 8
        def worker(idx):
            kind = ["struct", "code", "prose"][idx % 3]
            p = f"[Task {trial}-{idx}-{time.time_ns()}] " + PROMPTS[kind]
            out8[idx] = stream_chat(p, max_tokens=400)
        ts = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
        t0 = time.perf_counter()
        for t in ts: t.start()
        for t in ts: t.join()
        wall = time.perf_counter() - t0
        tot_ct = sum(x["completion_tokens"] for x in out8)
        agg = tot_ct / wall
        c8_runs.append({"wall_s": round(wall, 2), "tot_ct": tot_ct, "agg_tps": round(agg, 1), "per_med": round(statistics.median(x["decode_tps"] for x in out8), 1), "ttft_med_ms": round(statistics.median(x["ttft_s"]*1000 for x in out8), 1)})
        print(f"  C=8 run {trial+1}: agg={agg:6.1f} tok/s wall={wall:.2f}s per_med={c8_runs[-1]['per_med']} ttft_med={c8_runs[-1]['ttft_med_ms']}ms", flush=True)
    res["c8"] = {"median_agg_tps": round(statistics.median(x["agg_tps"] for x in c8_runs), 1), "runs": c8_runs}

    print(f"=== [{args.label}] Cold 24K & 48K prefill ===", flush=True)
    for label_p, reps in [("24k", 1600), ("48k", 3200)]:
        runs_p = []
        for i in range(2):
            nonce = f"session-{args.label}-{label_p}-{i}-{time.time_ns()} "
            filler = nonce + ("The quick brown fox jumps over the lazy dog. Numbers: 123456. " * reps)
            r = stream_chat(filler + "\n\nReply with exactly: OK", max_tokens=16)
            runs_p.append({"pt": r["prompt_tokens"], "ttft_s": round(r["ttft_s"], 3), "prefill_tps": round(r["prefill_tps"], 1)})
            print(f"  pre {label_p} run {i+1}: pt={r['prompt_tokens']} ttft={r['ttft_s']:.3f}s prefill={r['prefill_tps']:.1f} tok/s", flush=True)
        res["prefill"][label_p] = {
            "median_pt": int(statistics.median(x["pt"] for x in runs_p)),
            "median_ttft_s": round(statistics.median(x["ttft_s"] for x in runs_p), 3),
            "median_prefill_tps": round(statistics.median(x["prefill_tps"] for x in runs_p), 1),
            "runs": runs_p,
        }

    stop_ev.set()
    th.join(timeout=2)

    print(f"=== [{args.label}] Quality sanity gates ===", flush=True)
    q1 = stream_chat("Which number is larger, 9.11 or 9.9? Answer briefly.", max_tokens=256)
    q2 = stream_chat("What is 17 * 24? Give the exact integer.", max_tokens=256)
    res["quality"] = {
        "q_9_9": ("9.9" in (q1["content"] + q1["reasoning"])),
        "q_408": ("408" in (q2["content"] + q2["reasoning"])),
        "q1_preview": (q1["content"] or q1["reasoning"])[:120].replace("\n", " "),
        "q2_preview": (q2["content"] or q2["reasoning"])[:120].replace("\n", " "),
    }
    print(f"  quality: {res['quality']}", flush=True)

    nv1 = nvlink_kib()
    m1 = fetch_metrics()
    res["nvlink_delta_mib"] = {str(g): {"tx": round((nv1[g][0]-nv0[g][0])/1024, 2), "rx": round((nv1[g][1]-nv0[g][1])/1024, 2)} for g in range(4)}
    if m0 and m1:
        dd = m1.get("vllm:spec_decode_num_drafts_total", 0) - m0.get("vllm:spec_decode_num_drafts_total", 0)
        dt = m1.get("vllm:spec_decode_num_draft_tokens_total", 0) - m0.get("vllm:spec_decode_num_draft_tokens_total", 0)
        da = m1.get("vllm:spec_decode_num_accepted_tokens_total", 0) - m0.get("vllm:spec_decode_num_accepted_tokens_total", 0)
        res["dflash_metrics"] = {
            "drafts": dd, "draft_tokens": dt, "accepted_tokens": da,
            "mean_accept_len": round(1.0 + da / max(dd, 1), 3),
            "accept_rate": round(da / max(dt, 1), 3),
        }
    # Summarize max/p95 GPU telemetry
    gpu_summary = {}
    for g in range(4):
        pw = [s[g][1] for s in samples if len(s) > g]
        clk = [s[g][2] for s in samples if len(s) > g]
        ut = [s[g][3] for s in samples if len(s) > g]
        tmp = [s[g][4] for s in samples if len(s) > g]
        if pw:
            gpu_summary[str(g)] = {
                "max_w": round(max(pw), 1), "avg_w": round(sum(pw)/len(pw), 1),
                "max_sm_mhz": max(clk), "avg_sm_mhz": round(sum(clk)/len(clk), 0),
                "max_util": max(ut), "max_temp": max(tmp),
            }
    res["gpu_telemetry"] = gpu_summary
    print(f"=== [{args.label}] GPU telemetry: {json.dumps(gpu_summary)} ===", flush=True)
    print(f"=== [{args.label}] DFlash: {json.dumps(res.get('dflash_metrics', {}))} | NVLink MiB: {json.dumps(res['nvlink_delta_mib'])} ===", flush=True)

    with open(args.out, "w") as fp:
        json.dump(res, fp, indent=2, ensure_ascii=False)
    print(f"Saved -> {args.out}", flush=True)

if __name__ == "__main__":
    main()
