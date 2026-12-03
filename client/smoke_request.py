#!/usr/bin/env python3
"""Smoke test of a running server with a synthetic request (no internal data needed): one generated 512 x 512 PNG
(a red square on a blue background) + a short editing instruction, reasoning_effort high, answer constrained to a small
JSON schema. Prints the answer and the timings; exit code 0 only if the answer is valid JSON and generation stopped
normally.

  python3 client/smoke_request.py [--url http://127.0.0.1:30000] [--images 1]
"""
import argparse
import json
import struct
import sys
import tempfile
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from inkling_request import build_chat, stream_chat  # noqa: E402

SYSTEM = ("You rewrite a user's image-editing request into one precise instruction for an image editor. Look at the "
          "reference images, keep everything the user did not ask to change, and answer in the given JSON format.")
SCHEMA = {"type": "object", "additionalProperties": False, "required": ["image_roles", "instruction"],
          "properties": {"image_roles": {"type": "array", "items": {"type": "string"}}, "instruction": {"type": "string"}}}


def png(path, w=512, h=512):
    """Write an RGB PNG without third-party packages."""
    rows = b"".join(b"\x00" + b"".join(b"\xd0\x20\x20" if w // 4 <= x < 3 * w // 4 and h // 4 <= y < 3 * h // 4
                                       else b"\x30\x60\xc0" for x in range(w)) for y in range(h))
    chunk = lambda t, d: struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)  # noqa: E731
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
                     + chunk(b"IDAT", zlib.compress(rows, 6)) + chunk(b"IEND", b""))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:30000")
    ap.add_argument("--images", type=int, default=1)
    ap.add_argument("--max-tokens", type=int, default=8000)
    args = ap.parse_args()
    with tempfile.TemporaryDirectory() as d:
        imgs = [Path(d) / f"ref{i}.png" for i in range(args.images)]
        for p in imgs:
            png(p)
        parts = imgs + ["Make the red square green and move it to the top-left corner."]
        r = stream_chat(args.url, build_chat(SYSTEM, parts, schema=SCHEMA, effort="high", max_tokens=args.max_tokens))
    ok = r["done"] and not r.get("error") and r["finish"] == "stop" and r["valid"]
    dec = r["end"] - r["first"] if r["first"] else None
    print(json.dumps({"ok": ok, "images": args.images, "prompt_tokens": r["prompt_tokens"],
                      "completion_tokens": r["completion_tokens"], "reasoning_tokens": r["reasoning_tokens"],
                      "ttft_s": round(r["first"] - r["start"], 3) if r["first"] else None,
                      "latency_s": round(r["end"] - r["start"], 2),
                      "decode_tok_s": round((r["completion_tokens"] - 1) / dec, 1) if dec else None,
                      "finish": r["finish"], "error": r.get("error")}, ensure_ascii=False))
    print(r["answer"])
    print("SMOKE_OK" if ok else "SMOKE_FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
