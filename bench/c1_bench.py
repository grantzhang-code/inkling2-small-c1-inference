#!/usr/bin/env python3
"""Concurrency-1 tokens/s of Inkling-2-Small on a fixed request list (the number quoted for each server config).

The same requests, one at a time, in the same order for every config: the first --n entries of <bodies>/order.txt (the
measurements used the first 24 of 1,498 real auto1500 four-cell rewrite calls shuffled with seed 42: 21 one-image +
3 multi-image; v18b cell prompt, inline images, answer schema as response_format, reasoning_effort high, max_tokens
32000, temperature 1). Tokens are the server's completion_tokens (with speculative decoding one stream chunk can carry
several tokens). One throw-away warm-up request (512 tokens) first.

  python bench/c1_bench.py --url http://127.0.0.1:30000 --bodies <dir with order.txt> --n 24 --out <dir> [--server-log <log>]

<out>/summary.json:
  tok_s        = sum(completion tokens) / sum(request wall time)   <- the concurrency-1 number (includes prefill)
  decode_tok_s = sum(tokens - 1) / sum(end - first token)           <- pure decode speed
  accept_len   = mean "accept len" of the server's TP0 decode log lines inside the run (speculative configs only)
"""
import argparse, http.client, json, re, statistics as st, sys, time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

ap = argparse.ArgumentParser()
ap.add_argument("--url", required=True)
ap.add_argument("--bodies", type=Path, required=True)
ap.add_argument("--n", type=int, default=24)
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--server-log", type=Path)
ap.add_argument("--warmup-tokens", type=int, default=512, help="one throw-away request first (not counted)")
args = ap.parse_args()
args.out.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "client"))
from inkling_request import gemini_body_to_chat  # noqa: E402
U = urlparse(args.url)

order = [l.strip() for l in (args.bodies / "order.txt").read_text().splitlines() if l.strip()]


def payload(rel, max_tokens=None):
    req, _, _ = gemini_body_to_chat(json.loads((args.bodies / rel).read_text())["body"])
    req["stream"] = True
    req["stream_options"] = {"include_usage": True, "continuous_usage_stats": True}
    if max_tokens:
        req["max_tokens"] = max_tokens
    return json.dumps(req).encode()


def run_one(key, body):
    rec = {"key": key, "start": time.time(), "first": None, "first_answer": None, "end": None, "tokens": 0,
           "reasoning_tokens": None, "finish": None, "done": False, "text": ""}
    conn = http.client.HTTPConnection(U.hostname, U.port, timeout=3600)
    try:
        conn.request("POST", "/v1/chat/completions", body=body, headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        if resp.status != 200:
            rec["error"] = f"HTTP {resp.status} {resp.read()[:300]!r}"; return rec
        while True:
            line = resp.readline()
            if not line:
                break
            if not line.startswith(b"data: "):
                continue
            data = line[6:].strip()
            if data == b"[DONE]":
                rec["done"] = True; break
            now = time.time()
            ch = json.loads(data)
            u = ch.get("usage")
            if u:
                rec["tokens"] = max(rec["tokens"], u.get("completion_tokens") or 0)
                d = u.get("completion_tokens_details") or {}
                if d.get("reasoning_tokens") is not None:
                    rec["reasoning_tokens"] = d["reasoning_tokens"]
            for c in ch.get("choices") or []:
                d = c.get("delta") or {}
                if (d.get("reasoning_content") or d.get("content")) and rec["first"] is None:
                    rec["first"] = now
                if d.get("content"):
                    if rec["first_answer"] is None:
                        rec["first_answer"] = now
                    rec["text"] += d["content"]
                if c.get("finish_reason"):
                    rec["finish"] = c["finish_reason"]
    except Exception as e:  # noqa: BLE001
        rec["error"] = f"{type(e).__name__}: {e}"[:300]
    finally:
        rec["end"] = time.time(); conn.close()
    try:
        rec["valid"] = isinstance(json.loads(rec["text"]).get("instruction"), str)
    except Exception:  # noqa: BLE001
        rec["valid"] = False
    return rec


LOG_RE = re.compile(r"^\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)[^\]]*TP0[^\]]*\] Decode batch, #running-req: 1,.*?accept len: ([\d.]+).*?gen throughput \(token/s\): ([\d.]+)")


def server_stats(t0, t1):
    if not args.server_log or not args.server_log.exists():
        return {}
    acc, thr = [], []
    for line in args.server_log.read_text(errors="replace").splitlines():
        m = LOG_RE.match(line)
        if not m:
            continue
        ts = datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc).timestamp()
        if t0 <= ts <= t1 + 1:
            acc.append(float(m.group(2))); thr.append(float(m.group(3)))
    return {"log_lines": len(acc), "accept_len": round(st.mean(acc), 3) if acc else None,
            "log_gen_tok_s_mean": round(st.mean(thr), 1) if thr else None}


print(f"warm-up ({args.warmup_tokens} tokens) ...", flush=True)
w = run_one("warmup", payload(order[-1], args.warmup_tokens))
print(json.dumps({k: w.get(k) for k in ("tokens", "finish", "error")}), flush=True)

recs = []
t0 = time.time()
with open(args.out / "requests.jsonl", "w") as f:
    for i, rel in enumerate(order[:args.n]):
        r = run_one(rel, payload(rel))
        recs.append(r)
        f.write(json.dumps({k: v for k, v in r.items() if k != "text"} | {"answer_chars": len(r["text"])}, ensure_ascii=False) + "\n"); f.flush()
        dt = r["end"] - r["start"]
        print(f"{i + 1}/{args.n} {r['tokens']} tok {dt:.1f} s {r['tokens'] / dt if dt else 0:.0f} tok/s finish={r['finish']} "
              f"valid={r.get('valid')} {r.get('error', '')}", flush=True)
t1 = time.time()

ok = [r for r in recs if r["done"] and not r.get("error")]
wall = sum(r["end"] - r["start"] for r in ok)
dec = sum(r["end"] - r["first"] for r in ok if r["first"])
summary = {
    "url": args.url, "n": args.n, "completed": len(ok), "errors": sum(1 for r in recs if r.get("error")),
    "total_tokens": sum(r["tokens"] for r in ok), "wall_s": round(wall, 1),
    "tok_s": round(sum(r["tokens"] for r in ok) / wall, 1) if wall else None,
    "decode_tok_s": round(sum(r["tokens"] - 1 for r in ok if r["first"]) / dec, 1) if dec else None,
    "per_req_tok_s_p50": round(st.median(r["tokens"] / (r["end"] - r["start"]) for r in ok), 1) if ok else None,
    "ttft_p50": round(st.median(r["first"] - r["start"] for r in ok if r["first"]), 3) if ok else None,
    "latency_p50": round(st.median(r["end"] - r["start"] for r in ok), 1) if ok else None,
    "out_tokens_p50": round(st.median(r["tokens"] for r in ok)) if ok else None,
    "stop_rate": round(sum(r["finish"] == "stop" for r in ok) / len(ok), 4) if ok else None,
    "valid_rate": round(sum(bool(r.get("valid")) for r in ok) / len(ok), 4) if ok else None,
    "t0": t0, "t1": t1,
} | server_stats(t0, t1)
(args.out / "summary.json").write_text(json.dumps(summary, indent=1))
print(json.dumps(summary), flush=True)
print("C1_BENCH_DONE", flush=True)
