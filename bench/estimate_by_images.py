#!/usr/bin/env python3
"""Concurrency-1 latency ESTIMATE of the best config by number of reference images (1-12) -- not a measurement.

  estimate(question) = first-token time(n_img) + completion_tokens / decode_tok_s

  decode_tok_s = 499.0   measured: official runtime + TP8/EP8 + DSpark + MegaMoE + block verification, 24 real rewrite calls
                         one at a time (results/raw/c1_result_lines_20261130_1201.txt, o-tp8-dspark-mega-blockv,
                         "decode_tok_s": 499.0; end-to-end 488.2 tok/s incl. prefill)
  first token  = 0.15 + 0.07 * n_img s   fitted on the 2026-11-30 concurrency-1 runs (one image ~0.2 s, measured p50 0.23 s
                         on the official runtime; nine images ~0.8 s); multi-image first-token time was not measured on the
                         official runtime
  completion_tokens      per question, from the 2026-12-01 auto1500-v5 zero-shot run (1,540 questions, v18b prompts,
                         reasoning high; results/a1500v5_token_lengths_20261201.jsonl). Token counts do not depend on the
                         serving config; latency at concurrency 1 is almost entirely decode time.

  python bench/estimate_by_images.py [--tokens results/a1500v5_token_lengths_20261201.jsonl] [--decode-tok-s 499]
Prints a markdown table: per image count the median output / reasoning tokens and the estimate at the median output
length (the numbers reported on 2026-12-01), plus the mean of the per-question estimates.
"""
import argparse
import json
import statistics as st
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=Path, default=HERE / "results/a1500v5_token_lengths_20261201.jsonl")
    ap.add_argument("--decode-tok-s", type=float, default=499.0)
    ap.add_argument("--ttft-base", type=float, default=0.15)
    ap.add_argument("--ttft-per-image", type=float, default=0.07)
    args = ap.parse_args()
    rows = [json.loads(l) for l in args.tokens.read_text().splitlines() if l.strip()]
    ttft = lambda n: args.ttft_base + args.ttft_per_image * n  # noqa: E731
    est = lambda r: ttft(r["n_img"]) + r["completion_tokens"] / args.decode_tok_s  # noqa: E731

    def line(label, rs, n_for_ttft):
        out = st.median(r["completion_tokens"] for r in rs)
        think = st.median(r["reasoning_tokens"] for r in rs)
        at_median = ttft(n_for_ttft) + out / args.decode_tok_s
        return (f"| {label} | {len(rs):,} | {out:,.0f} | {think:,.0f} | {ttft(n_for_ttft):.2f} | **{at_median:.1f}** | "
                f"{st.mean(est(r) for r in rs):.1f} |")

    print("| 参考图张数 | 题数 | 输出 token 中位 | 其中思考 token 中位 | 首 token 估计（s） | **并发 1 耗时估算（s，按中位输出）** | 逐题估算的均值（s） |")
    print("|---|---|---|---|---|---|---|")
    by = {}
    for r in rows:
        by.setdefault(r["n_img"], []).append(r)
    for n in sorted(by):
        print(line(str(n), by[n], n))
    multi = [r for r in rows if r["n_img"] >= 5]
    print(line("5–12 合并", multi, round(st.mean(r["n_img"] for r in multi))))
    print(line("全部", rows, 1))


if __name__ == "__main__":
    main()
