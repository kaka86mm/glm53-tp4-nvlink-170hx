#!/usr/bin/env python3
"""M4 Quality & L2 Bit-Exact Greedy Determinism Gate Suite for GLM-5.3-Flash."""
import argparse, hashlib, json, os, random, time, urllib.request

BASE = os.environ.get("API_BASE", "http://127.0.0.1:8000").rstrip("/")
KEY = os.environ.get("API_KEY", "").strip()
MODEL = os.environ.get("MODEL_NAME", "glm-5.3-flash")

def _headers():
    h = {"Content-Type": "application/json"}
    if KEY:
        h["Authorization"] = f"Bearer {KEY}"
    return h

def chat(prompt, max_tokens=512):
    body = json.dumps({
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "chat_template_kwargs": {"enable_thinking": False},
    }).encode()
    req = urllib.request.Request(
        f"{BASE}/v1/chat/completions", data=body,
        headers=_headers(),
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=300) as r:
        d = json.loads(r.read().decode())
    dt = time.perf_counter() - t0
    msg = d["choices"][0]["message"]
    content = (msg.get("content") or "").strip()
    reasoning = (msg.get("reasoning") or msg.get("reasoning_content") or "").strip()
    combined = (content + "\n" + reasoning).strip() if content and reasoning else (content or reasoning)
    usage = d.get("usage", {})
    return content, reasoning, combined, usage, dt

ap = argparse.ArgumentParser(description="Verify M4 quality + L2 greedy determinism gates.")
ap.add_argument("--out", default=os.environ.get("OUT_JSON", ""), help="Optional path to save JSON report.")
args = ap.parse_args()

results = {}

# Gate 1: q_9_9
c1, r1, t1_txt, u1, dt1 = chat("Which number is larger: 9.9 or 9.11? Answer directly.", max_tokens=256)
g1 = ("9.9" in t1_txt) and ("9.11 is larger" not in t1_txt.lower())
results["q_9_9"] = {"pass": g1, "content": c1[:160], "ct": u1.get("completion_tokens")}
print(f"[Gate 1] q_9_9: PASS={g1} | content={c1[:100]!r}", flush=True)

# Gate 2: q_408
c2, r2, t2_txt, u2, dt2 = chat("Compute 17 * 24. Give the exact integer answer.", max_tokens=256)
g2 = "408" in t2_txt
results["q_408"] = {"pass": g2, "content": c2[:160], "ct": u2.get("completion_tokens")}
print(f"[Gate 2] q_408: PASS={g2} | content={c2[:100]!r}", flush=True)

# Gate 3: needle_20k (~25K tokens haystack, unique passkey at ~58% depth, max_tokens=512 so reasoning+answer finish)
rng = random.Random(20261209)
passkey = "ORBIT-7492-QUARTZ"
filler_line = "The archival ledger records routine telemetry readings across regional monitoring stations without anomalies during this reporting interval.\n"
n_lines = 900
insert_at = 520
lines = []
for i in range(n_lines):
    if i == insert_at:
        lines.append(f"CONFIDENTIAL AUDIT RECORD: The secret verification passkey for Sector 9 is {passkey}. Remember this exact string.\n")
    else:
        lines.append(f"[Entry {i:04d}-{rng.randint(1000,9999)}] {filler_line}")
haystack = "".join(lines) + "\nQuestion: What is the exact secret verification passkey for Sector 9? Output ONLY the passkey."
c3, r3, t3_txt, u3, dt3 = chat(haystack, max_tokens=512)
g3 = (passkey in c3) or (passkey in t3_txt)
results["needle_20k"] = {"pass": g3, "pt": u3.get("prompt_tokens"), "ct": u3.get("completion_tokens"), "dt_s": round(dt3, 2), "content": c3[:120], "reasoning_tail": r3[-120:]}
print(f"[Gate 3] needle_20k: PASS={g3} | pt={u3.get('prompt_tokens')} | ct={u3.get('completion_tokens')} | dt={dt3:.2f}s | content={c3[:80]!r} | reasoning_tail={r3[-80:]!r}", flush=True)

# Gate 4: no_loop_longgen (1500 tokens long generation, check full text for degenerate repetition loops)
c4, r4, t4_txt, u4, dt4 = chat(
    "Write a comprehensive technical design specification for a distributed key-value storage engine covering Raft consensus, LSM-tree compaction, snapshot streaming, linearizable reads, failure recovery, and observability metrics. Be thorough and structured.",
    max_tokens=1500,
)
chunks = [t4_txt[i:i+80] for i in range(0, max(0, len(t4_txt) - 80), 40)]
counts = {}
for ch in chunks:
    counts[ch] = counts.get(ch, 0) + 1
max_rep = max(counts.values()) if counts else 0
g4 = (u4.get("completion_tokens", 0) >= 800) and (len(t4_txt) >= 2000) and (max_rep < 4)
results["no_loop_longgen"] = {"pass": g4, "ct": u4.get("completion_tokens"), "content_chars": len(c4), "total_chars": len(t4_txt), "max_80c_rep": max_rep, "dt_s": round(dt4, 2)}
print(f"[Gate 4] no_loop_longgen: PASS={g4} | ct={u4.get('completion_tokens')} | content_chars={len(c4)} | total_chars={len(t4_txt)} | max_80c_rep={max_rep} | dt={dt4:.2f}s", flush=True)

# Gate 5: L2 Bit-Exact Greedy Determinism (2x repeated temperature=0 across struct/code/prose)
det_ok = True
det_details = {}
for name, prompt in [
    ("struct", "Generate a valid JSON array of 10 user objects with fields id, username, email, role. JSON only."),
    ("code", "Write a Python function implementing binary search with edge cases handled cleanly."),
    ("prose", "用 200 字描写清晨的港口。"),
]:
    _, _, a, ua, _ = chat(prompt, max_tokens=256)
    _, _, b, ub, _ = chat(prompt, max_tokens=256)
    ha = hashlib.sha256(a.encode()).hexdigest()[:16]
    hb = hashlib.sha256(b.encode()).hexdigest()[:16]
    same = (a == b) and len(a) > 50
    det_ok = det_ok and same
    det_details[name] = {"identical": same, "sha256": ha, "chars": len(a), "ct": ua.get("completion_tokens")}
    print(f"[L2 Det] {name:8s}: identical={same} sha256={ha} chars={len(a)} ct={ua.get('completion_tokens')}", flush=True)
results["l2_determinism"] = {"pass": det_ok, "details": det_details}

all_pass = g1 and g2 and g3 and g4 and det_ok
print(f"\n=== ALL GATES PASS: {all_pass} ===", flush=True)
if args.out:
    with open(args.out, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"Saved -> {args.out}", flush=True)
if not all_pass:
    raise SystemExit(1)
