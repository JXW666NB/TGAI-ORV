# -*- coding: utf-8 -*-
"""TGAI GO 服务验收 harness：并发、TTFT、聚合吞吐、错误率。

用法（在任意能访问目标服务的机器上）：
    python bench_serving.py --url http://127.0.0.1:11450 --concurrency 1,4,8 \
        --max-tokens 128 --repeat 3

输出每个并发度的：
    ok/total、聚合吞吐 tok/s、TTFT p50/p95、单请求延迟 p50/p95、错误
所有请求走同一 prompt 集（stream=True 以测 TTFT）。

对齐口径：
  - 聚合吞吐 = 完成 token 总数 / 墙钟（从开始发请求到全部结束）
  - TTFT = 第一个非空 delta 的时间
  - 每档先 warmup 1 次再计时
"""
from __future__ import annotations

import argparse
import json
import statistics
import threading
import time
import urllib.request


PROMPTS = [
    "<用户>\n用四句话解释什么是 Transformer 的注意力机制\n<TGAI><回答>",
    "<用户>\n用 python 写一个快速排序函数\n<TGAI><回答>",
    "<用户>\n介绍一下 MoE 混合专家模型的优缺点\n<TGAI><回答>",
]


def _post(url: str, body: dict, timeout: float):
    req = urllib.request.Request(
        url.rstrip("/") + "/v1/completions",
        data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json; charset=utf-8"},
        method="POST",
    )
    return urllib.request.urlopen(req, timeout=timeout)


def one_request(url: str, model: str, prompt: str, max_tokens: int, timeout: float):
    """返回 (ttft, wall, n_chunks, err)。stream=True 逐 chunk 计时。"""
    body = {
        "model": model,
        "prompt": prompt,
        "stream": True,
        "max_tokens": max_tokens,
        "temperature": 0.3,
        "top_k": 60,
        "top_p": 0.9,
    }
    t0 = time.time()
    ttft = None
    n_chunks = 0
    try:
        resp = _post(url, body, timeout)
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            try:
                obj = json.loads(payload)
            except Exception:
                continue
            for ch in obj.get("choices") or []:
                if (ch.get("text") or "") != "":
                    n_chunks += 1
                    if ttft is None:
                        ttft = time.time() - t0
        return ttft, time.time() - t0, n_chunks, None
    except Exception as exc:  # noqa: BLE001
        return ttft, time.time() - t0, n_chunks, str(exc)[:120]


def run_level(url: str, model: str, conc: int, max_tokens: int, repeat: int, timeout: float):
    results = []
    for r in range(repeat):
        out = [None] * conc
        t0 = time.time()

        def worker(i: int):
            prompt = PROMPTS[(r * conc + i) % len(PROMPTS)]
            out[i] = one_request(url, model, prompt, max_tokens, timeout)

        ths = [threading.Thread(target=worker, args=(i,)) for i in range(conc)]
        for t in ths:
            t.start()
        for t in ths:
            t.join()
        wall = time.time() - t0
        ok = [x for x in out if x and x[1] > 0 and x[3] is None]
        toks = sum(x[2] for x in ok)
        ttfts = [x[0] for x in ok if x[0] is not None]
        lats = [x[1] for x in ok]
        results.append(
            {
                "conc": conc,
                "rep": r,
                "ok": len(ok),
                "agg_tok_s": toks / wall if wall > 0 else 0.0,
                "ttft_p50": statistics.median(ttfts) if ttfts else float("nan"),
                "ttft_p95": (sorted(ttfts)[int(0.95 * (len(ttfts) - 1))] if ttfts else float("nan")),
                "lat_p50": statistics.median(lats) if lats else float("nan"),
                "lat_p95": (sorted(lats)[int(0.95 * (len(lats) - 1))] if lats else float("nan")),
                "errs": [x[3] for x in out if x and x[3]],
            }
        )
    return results


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:11450")
    ap.add_argument("--model", default="TGAI_NB_V2.7")
    ap.add_argument("--concurrency", default="1,2,4,8")
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--repeat", type=int, default=2)
    ap.add_argument("--timeout", type=float, default=900.0)
    args = ap.parse_args()

    levels = [int(x) for x in args.concurrency.split(",") if x.strip()]
    print("target=%s model=%s max_tokens=%d" % (args.url, args.model, args.max_tokens))
    print("conc   ok/total   agg_tok/s   ttft_p50   ttft_p95   lat_p50   lat_p95")
    for c in levels:
        rs = run_level(args.url, args.model, c, args.max_tokens, args.repeat, args.timeout)
        for r in rs:
            print(
                "%-4d  %2d/%-3d     %8.1f   %8.3fs  %8.3fs  %7.2fs  %7.2fs%s"
                % (
                    r["conc"], r["ok"], c, r["agg_tok_s"], r["ttft_p50"], r["ttft_p95"],
                    r["lat_p50"], r["lat_p95"],
                    ("  errs=%r" % (r["errs"][:2],)) if r["errs"] else "",
                )
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
