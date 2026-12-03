#!/usr/bin/env python3
"""Offline self-test (no GPU): a fake streaming OpenAI server checks client/inkling_request.py, infer.py and
bench/c1_bench.py parse the SGLang stream the way the measurements did; with --bodies it also converts real captured rewrite calls.

  python tests/selftest_offline.py [--bodies <dir with order.txt and the *.body.json files it lists>]
"""
import argparse
import json
import subprocess
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "client"))
from inkling_request import build_chat, gemini_body_to_chat, stream_chat  # noqa: E402

THINK, ANSWER = ["Let me ", "look at ", "the image."], ['{"instruction": ', '"make the sky blue"}']


class Fake(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        assert req["stream"] and req["stream_options"]["continuous_usage_stats"]
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        n = 0
        chunks = [("reasoning_content", t) for t in THINK] + [("content", t) for t in ANSWER]
        for i, (k, t) in enumerate(chunks):
            n += 3                                  # speculative decoding: several tokens per chunk
            ch = {"choices": [{"delta": {k: t}, "finish_reason": "stop" if i == len(chunks) - 1 else None}],
                  "usage": {"prompt_tokens": 100, "completion_tokens": n}}
            self.wfile.write(b"data: " + json.dumps(ch).encode() + b"\n\n")
        final = {"choices": [], "usage": {"prompt_tokens": 100, "completion_tokens": n,
                                          "completion_tokens_details": {"reasoning_tokens": 3 * len(THINK)}}}
        self.wfile.write(b"data: " + json.dumps(final).encode() + b"\n\ndata: [DONE]\n\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bodies", type=Path)
    args = ap.parse_args()
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Fake)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_port}"

    r = stream_chat(url, build_chat("sys", ["hello"], schema={"type": "object"}))
    assert r["done"] and r["finish"] == "stop" and r["valid"], r
    assert r["completion_tokens"] == 15 and r["reasoning_tokens"] == 9 and r["tokens_at_first_answer"] == 12, r
    assert r["reasoning"] == "".join(THINK) and json.loads(r["answer"]) == {"instruction": "make the sky blue"}
    assert r["start"] <= r["first"] <= r["first_answer"] <= r["end"]
    print("stream_chat OK")

    from smoke_request import png
    with tempfile.TemporaryDirectory() as d:
        img, sch = Path(d) / "a.png", Path(d) / "schema.json"
        png(img)
        sch.write_text(json.dumps({"type": "object", "properties": {"instruction": {"type": "string"}}}))
        p = subprocess.run([sys.executable, str(ROOT / "infer.py"), "--url", url, "--image", str(img), "--text", "x",
                            "--schema", str(sch)], capture_output=True, text=True, timeout=60)
        assert p.returncode == 0 and json.loads(p.stdout) == {"instruction": "make the sky blue"}, p.stdout + p.stderr
        (Path(d) / "req.jsonl").write_text(json.dumps({"id": "q1", "images": ["a.png"], "text": "x"}) + "\n")
        for _ in range(2):   # second run resumes: nothing left to do
            p = subprocess.run([sys.executable, str(ROOT / "infer.py"), "--url", url, "--jsonl", str(Path(d) / "req.jsonl"),
                                "--out", str(Path(d) / "out.jsonl")], capture_output=True, text=True, timeout=60)
            assert p.returncode == 0, p.stderr
        rows = [json.loads(l) for l in (Path(d) / "out.jsonl").read_text().splitlines()]
        assert len(rows) == 1 and rows[0]["finish"] == "stop" and rows[0]["completion_tokens"] == 15, rows
    print("infer.py OK")

    if args.bodies:
        order = [l.strip() for l in (args.bodies / "order.txt").read_text().splitlines() if l.strip()]
        for rel in order:
            body = json.loads((args.bodies / rel).read_text())["body"]
            req, n_img, _ = gemini_body_to_chat(body)
            assert req["messages"][0]["content"] == "".join(p["text"] for p in body["systemInstruction"]["parts"])
            assert n_img == sum("inlineData" in p for p in body["contents"][0]["parts"]) >= 1
            assert req["reasoning_effort"] == "high" and req["max_tokens"] == 32000
            assert req["response_format"]["json_schema"]["schema"] == body["generationConfig"]["responseJsonSchema"]
        print(f"gemini_body_to_chat OK on {len(order)} captured calls")
        with tempfile.TemporaryDirectory() as out:
            p = subprocess.run([sys.executable, str(ROOT / "bench/c1_bench.py"), "--url", url, "--bodies", str(args.bodies),
                                "--n", "3", "--out", out], capture_output=True, text=True, timeout=120)
            assert p.returncode == 0 and "C1_BENCH_DONE" in p.stdout, p.stdout + p.stderr
            s = json.loads((Path(out) / "summary.json").read_text())
            assert s["completed"] == 3 and s["total_tokens"] == 45 and s["valid_rate"] == 1.0, s
        print("c1_bench OK")
    srv.shutdown()
    print("SELFTEST_OK")


if __name__ == "__main__":
    main()
