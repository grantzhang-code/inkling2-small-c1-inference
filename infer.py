#!/usr/bin/env python3
"""Inkling-2-Small inference against the running server (bash run.sh serve). Python 3 standard library only.

Single request (answer on stdout, timings on stderr):
  python3 infer.py --image ref1.png --image ref2.jpg --text "Replace the cat on the left with a dog" \
      [--system prompt.txt] [--schema schema.json] [--effort high] [--max-tokens 32000] [--out answer.json]

Batch, one request at a time (= concurrency 1, the measured setting):
  python3 infer.py --jsonl requests.jsonl --out results.jsonl
  each input line: {"id": "...", "images": ["a.png", ...], "text": "...", "system": "...", "schema": {...}}
  ("system" / "schema" optional per line, otherwise --system / --schema; image paths relative to the JSONL file)
  rows whose id is already in --out are skipped, so a rerun resumes.

Request = OpenAI chat completions: system prompt + [images as base64 data URLs, text] in order, reasoning_effort high,
max_tokens 32000, temperature = server default (1), and with --schema the answer constrained to that JSON schema.
Output per request: answer (parsed JSON when a schema is given), reasoning_content (--keep-reasoning), token counts
from the server, ttft_s / latency_s.
"""
import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "client"))
from inkling_request import build_chat, stream_chat  # noqa: E402

DEFAULT_SYSTEM = "You are a careful image-editing assistant. Look at every reference image before answering."


def run(url, system, images, text, schema, effort, max_tokens, keep_reasoning):
    req = build_chat(system, [Path(p) for p in images] + [text], schema=schema, effort=effort, max_tokens=max_tokens)
    r = stream_chat(url, req)
    answer = r["answer"]
    if schema:
        try:
            answer = json.loads(answer)
        except ValueError:
            pass
    out = {"answer": answer, "finish": r["finish"], "error": r.get("error"),
           "images": len(images), "prompt_tokens": r["prompt_tokens"], "completion_tokens": r["completion_tokens"],
           "reasoning_tokens": r["reasoning_tokens"],
           "ttft_s": round(r["first"] - r["start"], 3) if r["first"] else None, "latency_s": round(r["end"] - r["start"], 2)}
    if keep_reasoning:
        out["reasoning"] = r["reasoning"]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default=f"http://127.0.0.1:{os.environ.get('PORT', '30000')}")
    ap.add_argument("--image", action="append", default=[], help="reference image, repeatable, in order")
    ap.add_argument("--text", help="user text (single request)")
    ap.add_argument("--jsonl", type=Path, help="batch input, one request per line")
    ap.add_argument("--system", type=Path, help="system prompt file (default: a generic one)")
    ap.add_argument("--schema", type=Path, help="JSON schema file for the answer (constrained decoding)")
    ap.add_argument("--effort", default="high", choices=["high", "medium", "low"])
    ap.add_argument("--max-tokens", type=int, default=32000)
    ap.add_argument("--keep-reasoning", action="store_true", help="also return the reasoning text")
    ap.add_argument("--out", type=Path, help="single: write the result JSON here; batch: results JSONL (required)")
    args = ap.parse_args()
    system = args.system.read_text() if args.system else DEFAULT_SYSTEM
    schema = json.loads(args.schema.read_text()) if args.schema else None

    if args.jsonl:
        if not args.out:
            ap.error("--jsonl needs --out")
        done = set()
        if args.out.exists():
            done = {json.loads(l)["id"] for l in args.out.read_text().splitlines() if l.strip()}
        rows = [json.loads(l) for l in args.jsonl.read_text().splitlines() if l.strip()]
        base = args.jsonl.resolve().parent
        with args.out.open("a") as f:
            for i, row in enumerate(rows):
                rid = row.get("id", str(i))
                if rid in done:
                    continue
                imgs = [p if Path(p).is_absolute() else str(base / p) for p in row.get("images", [])]
                res = run(args.url, row.get("system", system), imgs, row["text"], row.get("schema", schema),
                          args.effort, args.max_tokens, args.keep_reasoning)
                f.write(json.dumps({"id": rid, **res}, ensure_ascii=False) + "\n")
                f.flush()
                print(f"{i + 1}/{len(rows)} id={rid} images={res['images']} {res['latency_s']} s "
                      f"tokens={res['completion_tokens']} finish={res['finish']} {res['error'] or ''}", file=sys.stderr)
        return

    if not args.text:
        ap.error("give --text (and --image ...) or --jsonl")
    res = run(args.url, system, args.image, args.text, schema, args.effort, args.max_tokens, args.keep_reasoning)
    if args.out:
        args.out.write_text(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k not in ("answer", "reasoning")}, ensure_ascii=False), file=sys.stderr)
    a = res["answer"]
    print(json.dumps(a, ensure_ascii=False, indent=1) if isinstance(a, (dict, list)) else a)
    sys.exit(0 if res["finish"] == "stop" and not res["error"] else 1)


if __name__ == "__main__":
    main()
