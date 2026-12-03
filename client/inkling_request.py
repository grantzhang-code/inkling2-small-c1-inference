#!/usr/bin/env python3
"""Client side of the Inkling-2-Small rewrite call (OpenAI chat API served by SGLang).

The four-cell rewrite requests were captured as Gemini generateContent bodies ({"key", "body"} files, *.body.json).
gemini_body_to_chat() turns one into the chat request every Inkling measurement used, changing nothing of the request:
  system message = systemInstruction text (the v18b cell prompt), byte-identical
  user message   = the same parts in the same order (text as text, inlineData as image_url data URLs, same bytes)
  answer schema  = generationConfig.responseJsonSchema as response_format json_schema (constrained decoding)
  thinking       = thinkingConfig.thinkingLevel HIGH/MEDIUM/LOW -> reasoning_effort high/medium/low
  output cap     = maxOutputTokens (32000); sampling = server defaults (temperature 1)
build_chat() makes the same request from plain pieces. stream_chat() sends it with streaming and returns the answer,
the reasoning text, the server's token counts and the client-side timings.

  python client/inkling_request.py --url http://127.0.0.1:30000 --body some.body.json        # one call, prints a summary
"""
import argparse
import base64
import http.client
import io
import json
import math
import mimetypes
import struct
import time
from pathlib import Path
from urllib.parse import urlparse

EFFORT = {"HIGH": "high", "MEDIUM": "medium", "LOW": "low", "MINIMAL": "minimal"}
MODEL = "inkling2-small"      # --served-model-name of serve/serve_c1_best.sh


def image_size(data: bytes):
    """(w, h) of a PNG / JPEG (anything else via PIL) without decoding the pixels."""
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return struct.unpack(">II", data[16:24])
    if data[:2] == b"\xff\xd8":
        i = 2
        while i < len(data):
            if data[i] != 0xFF:
                i += 1
                continue
            marker = data[i + 1]
            if marker in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF):
                h, w = struct.unpack(">HH", data[i + 5:i + 9])
                return w, h
            i += 2 + struct.unpack(">H", data[i + 2:i + 4])[0]
    from PIL import Image
    with Image.open(io.BytesIO(data)) as im:
        return im.size


def image_tokens_est(data: bytes):
    """Rough vision-token count used only for reporting: one token per 40 x 40 pixel patch."""
    w, h = image_size(data)
    return math.ceil(w / 40) * math.ceil(h / 40)


def gemini_body_to_chat(body, model=MODEL, schema=True):
    """Gemini generateContent body -> (OpenAI chat request, number of images, estimated image tokens)."""
    system = "".join(p["text"] for p in body["systemInstruction"]["parts"])
    content, n_img, img_tok = [], 0, 0
    for part in body["contents"][0]["parts"]:
        if "text" in part:
            content.append({"type": "text", "text": part["text"]})
        elif "inlineData" in part:
            d = part["inlineData"]
            n_img += 1
            img_tok += image_tokens_est(base64.b64decode(d["data"]))
            content.append({"type": "image_url", "image_url": {"url": f"data:{d['mimeType']};base64,{d['data']}"}})
        else:
            raise ValueError(f"unexpected part {list(part)}")
    g = body["generationConfig"]
    req = {"model": model, "messages": [{"role": "system", "content": system}, {"role": "user", "content": content}],
           "max_tokens": g.get("maxOutputTokens", 32000),
           "reasoning_effort": EFFORT[g.get("thinkingConfig", {}).get("thinkingLevel", "HIGH")]}
    if schema:
        req["response_format"] = {"type": "json_schema",
                                  "json_schema": {"name": "rewrite", "schema": g["responseJsonSchema"], "strict": True}}
    return req, n_img, img_tok


def build_chat(system, parts, schema=None, effort="high", max_tokens=32000, model=MODEL):
    """parts: list of str (text) or Path (image file), in order."""
    content = []
    for p in parts:
        if isinstance(p, Path):
            mime = mimetypes.guess_type(p.name)[0] or "image/png"
            content.append({"type": "image_url",
                            "image_url": {"url": f"data:{mime};base64,{base64.b64encode(p.read_bytes()).decode()}"}})
        else:
            content.append({"type": "text", "text": p})
    req = {"model": model, "messages": [{"role": "system", "content": system}, {"role": "user", "content": content}],
           "max_tokens": max_tokens, "reasoning_effort": effort}
    if schema:
        req["response_format"] = {"type": "json_schema", "json_schema": {"name": "answer", "schema": schema, "strict": True}}
    return req


def stream_chat(url, req, timeout=3600):
    """Send one streaming chat request. Timings are client wall clock (time.time()):
    start, first (first reasoning or answer token), first_answer (first answer token = end of thinking), end.
    Token counts are the server's: completion_tokens, reasoning_tokens, prompt_tokens; tokens_at_first_answer is the
    running completion count when the first answer chunk arrived (thinking tokens, to within one stream chunk)."""
    u = urlparse(url)
    req = dict(req, stream=True, stream_options={"include_usage": True, "continuous_usage_stats": True})
    rec = {"start": time.time(), "first": None, "first_answer": None, "end": None, "completion_tokens": 0,
           "reasoning_tokens": None, "prompt_tokens": None, "tokens_at_first_answer": None, "finish": None,
           "done": False, "answer": "", "reasoning": ""}
    conn = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=timeout)
    try:
        conn.request("POST", "/v1/chat/completions", body=json.dumps(req).encode(), headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        if resp.status != 200:
            rec["error"] = f"HTTP {resp.status} {resp.read()[:300]!r}"
            return rec
        while True:
            line = resp.readline()
            if not line:
                break
            if not line.startswith(b"data: "):
                continue
            data = line[6:].strip()
            if data == b"[DONE]":
                rec["done"] = True
                break
            now = time.time()
            ch = json.loads(data)
            us = ch.get("usage")
            if us:
                rec["completion_tokens"] = max(rec["completion_tokens"], us.get("completion_tokens") or 0)
                rec["prompt_tokens"] = us.get("prompt_tokens", rec["prompt_tokens"])
                det = us.get("completion_tokens_details") or {}
                if det.get("reasoning_tokens") is not None:
                    rec["reasoning_tokens"] = det["reasoning_tokens"]
            for c in ch.get("choices") or []:
                d = c.get("delta") or {}
                if (d.get("reasoning_content") or d.get("content")) and rec["first"] is None:
                    rec["first"] = now
                if d.get("reasoning_content"):
                    rec["reasoning"] += d["reasoning_content"]
                if d.get("content"):
                    if rec["first_answer"] is None:
                        rec["first_answer"] = now
                        rec["tokens_at_first_answer"] = (us or {}).get("completion_tokens")
                    rec["answer"] += d["content"]
                if c.get("finish_reason"):
                    rec["finish"] = c["finish_reason"]
    except Exception as e:  # noqa: BLE001
        rec["error"] = f"{type(e).__name__}: {e}"[:300]
    finally:
        rec["end"] = time.time()
        conn.close()
    try:
        rec["valid"] = isinstance(json.loads(rec["answer"]).get("instruction"), str)
    except Exception:  # noqa: BLE001
        rec["valid"] = False
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:30000")
    ap.add_argument("--body", type=Path, required=True, help="a captured {key, body} Gemini request file")
    args = ap.parse_args()
    req, n_img, img_tok = gemini_body_to_chat(json.loads(args.body.read_text())["body"])
    r = stream_chat(args.url, req)
    print(json.dumps({"images": n_img, "image_tokens_est": img_tok, "prompt_tokens": r["prompt_tokens"],
                      "completion_tokens": r["completion_tokens"], "reasoning_tokens": r["reasoning_tokens"],
                      "ttft_s": round(r["first"] - r["start"], 3) if r["first"] else None,
                      "latency_s": round(r["end"] - r["start"], 2), "finish": r["finish"], "valid": r["valid"],
                      "error": r.get("error")}, ensure_ascii=False))
    print(r["answer"])


if __name__ == "__main__":
    main()
