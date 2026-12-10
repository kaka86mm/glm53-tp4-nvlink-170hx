#!/usr/bin/env python3
"""50K Cold Unique-Nonce Needle-in-a-Haystack Verification for GLM-5.3-Flash."""
import json, os, re, time, urllib.request

BASE = os.environ.get("API_BASE", "http://127.0.0.1:8000").rstrip("/")
MODEL = os.environ.get("MODEL_NAME", "glm-5.3-flash")
API_KEY = os.environ.get("API_KEY", "").strip()

def _headers():
    h = {"Content-Type": "application/json"}
    if API_KEY:
        h["Authorization"] = f"Bearer {API_KEY}"
    return h

def get_metrics():
    req = urllib.request.Request(f"{BASE}/metrics", headers=_headers())
    txt = urllib.request.urlopen(req, timeout=10).read().decode()
    out = {}
    for k in [
        "vllm:request_prefill_time_seconds_sum",
        "vllm:time_to_first_token_seconds_sum",
        "vllm:request_queue_time_seconds_sum",
        "vllm:prompt_tokens_total",
        "vllm:prefix_cache_hits_total",
    ]:
        m = re.search(rf"^{re.escape(k)}\{{[^}}]*\}}\s+([0-9.eE+-]+)", txt, re.M)
        if m:
            out[k] = float(m.group(1))
    return out

ts = int(time.time())
nonce = f"ZEBRA-{ts % 100000}-TOPAZ"
filler = "The quick brown fox jumps over the lazy dog in an endless meadow of green grass and wildflowers. "
blocks = [f"[Paragraph {i} uid={ts}-{i}] " + filler * 8 for i in range(300)]
blocks[150] += f" SECRET PASSKEY: {nonce}. Remember this exact passkey. "
prompt = (
    "Read the following document carefully and output ONLY the exact SECRET PASSKEY.\n\n"
    + "\n".join(blocks)
    + "\n\nOutput ONLY the exact SECRET PASSKEY:"
)

m0 = get_metrics()
t0 = time.perf_counter()
req = urllib.request.Request(
    f"{BASE}/v1/chat/completions",
    data=json.dumps({
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 256,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }).encode(),
    headers=_headers(),
)
ttft = None
chunks = []
reason = []
usage = None
with urllib.request.urlopen(req, timeout=180) as resp:
    for raw in resp:
        s = raw.decode().strip()
        if not s.startswith("data:"):
            continue
        d = s[5:].strip()
        if d == "[DONE]":
            break
        obj = json.loads(d)
        if obj.get("usage"):
            usage = obj["usage"]
        ch = obj.get("choices", [])
        if ch:
            delta = ch[0].get("delta", {})
            c = delta.get("content") or ""
            r = delta.get("reasoning_content") or delta.get("reasoning") or ""
            if (c or r) and ttft is None:
                ttft = time.perf_counter() - t0
            if c:
                chunks.append(c)
            if r:
                reason.append(r)
dt = time.perf_counter() - t0
m1 = get_metrics()
content = "".join(chunks).strip()
pt = (usage or {}).get("prompt_tokens", int(m1["vllm:prompt_tokens_total"] - m0["vllm:prompt_tokens_total"]))
hits = m1["vllm:prefix_cache_hits_total"] - m0["vllm:prefix_cache_hits_total"]
v_ttft = m1["vllm:time_to_first_token_seconds_sum"] - m0["vllm:time_to_first_token_seconds_sum"]
v_pre = m1["vllm:request_prefill_time_seconds_sum"] - m0["vllm:request_prefill_time_seconds_sum"]
v_q = m1["vllm:request_queue_time_seconds_sum"] - m0["vllm:request_queue_time_seconds_sum"]
print(f"needle_50k PASS={nonce in content} nonce={nonce} pt={pt} hits={hits:.0f}")
print(f"http_ttft={ttft:.3f}s ({pt/ttft:.1f} tok/s) | vllm_ttft={v_ttft:.3f}s | vllm_prefill={v_pre:.3f}s ({pt/v_pre:.1f} tok/s) | queue={v_q:.4f}s | total={dt:.3f}s")
print(f"content={content!r}")
assert nonce in content, f"50K needle mismatch: expected {nonce}, got {content!r}"
