# -*- coding: utf-8 -*-
"""低流量 V100 ops：发命令不等结果（sendpy），过一会儿单次拉结果（collect）。

为什么：ntfy.sh 每个 IP 的请求 bucket 只有 burst 60 / 每 5s 补 1（~12 req/min）。
`v100_ops_client.py` 的 send_and_collect 会每 8s poll 直到结果 → 一个 90s 的 run 要花
十几二十个请求，很容易把桶打空（→ 429 → TIMEOUT，其实任务已经跑完）。
本脚本：sendpy 只 POST 一次；collect 只 GET 一次（since=N 分钟），中间本地 sleep 完全不打 ntfy。

用法:
    python tools/v100_ops_bg.py sendpy <file.py> [timeout_sec]
    python tools/v100_ops_bg.py collect [--rid RID] [--since 15m]
"""
import argparse
import json
import os
import sys
import time
import uuid

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from v100_ops_client import load_cfg, _post_msg, _poll  # noqa: E402

STATE = os.environ.get("V100_OPS_BG_STATE") or os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "_bg_state.json")


def _state_path(cfg_path):
    return STATE if os.path.isabs(STATE) else os.path.join(os.path.dirname(cfg_path), "v100_ops_bg_state.json")


def cmd_sendpy(cfg, args):
    code = open(args.file, encoding="utf-8").read()
    rid = uuid.uuid4().hex[:12]
    payload = {"kind": "py", "code": code, "timeout": args.timeout, "cwd": None,
               "k": "cmd", "id": rid, "token": cfg["token"]}
    st = _post_msg(cfg["ntfy"], cfg["cmd_topic"], json.dumps(payload, ensure_ascii=False))
    with open(args.state, "w", encoding="utf-8") as f:
        json.dump({"rid": rid, "ts": time.time(), "file": args.file, "timeout": args.timeout}, f)
    print("SENT rid=%s http=%s at %s" % (rid, st, time.strftime("%H:%M:%S")))
    return 0


def cmd_collect(cfg, args):
    rid = args.rid
    if not rid and os.path.exists(args.state):
        try:
            rid = json.load(open(args.state, encoding="utf-8")).get("rid")
        except Exception:
            rid = None
    msgs = _poll(cfg["ntfy"], cfg["res_topic"], since=args.since, timeout=60)
    if not args.rid and not args.show_recent:
        # filter to our rid only
        pass
    chunks = {}
    total = None
    for j in msgs:
        try:
            m = json.loads(j.get("message") or "{}")
        except Exception:
            continue
        if m.get("k") != "res":
            continue
        if rid and m.get("id") == rid:
            chunks[int(m["seq"])] = m["d"]
            total = int(m["n"])
    if total is not None and len(chunks) >= total:
        js = "".join(chunks[i] for i in range(total))
        r = json.loads(js)
        print("COLLECTED rid=%s rc=%s sec=%s" % (rid, r.get("rc"), r.get("sec")))
        if r.get("out"):
            print(r["out"].rstrip("\n"))
        if r.get("err"):
            print("[stderr]", r["err"].rstrip("\n")[:3000])
        return 0
    print("NO RESULT for rid=%s (res msgs %d)" % (rid, len(msgs)))
    if args.show_recent:
        for j in msgs[-6:]:
            try:
                m = json.loads(j.get("message") or "{}")
                print(" recent:", j.get("time"), m.get("id"), m.get("n"), str(m.get("d"))[:80])
            except Exception:
                pass
    return 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--state", default=None)
    sub = ap.add_subparsers(dest="cmd")
    sp = sub.add_parser("sendpy")
    sp.add_argument("file")
    sp.add_argument("timeout", nargs="?", type=int, default=300)
    sp.add_argument("--state", default=None)
    sc = sub.add_parser("collect")
    sc.add_argument("--rid", default=None)
    sc.add_argument("--since", default="15m")
    sc.add_argument("--show-recent", action="store_true")
    sc.add_argument("--state", default=None)
    a = ap.parse_args()
    cfg_path = a.config or os.environ.get("V100_OPS_CONFIG") or os.path.expanduser("~/.v100_ops.json")
    cfg = load_cfg(cfg_path)
    st = getattr(a, "state", None) or os.environ.get("V100_OPS_BG_STATE") or _state_path(cfg_path)
    a.state = st
    if a.cmd == "sendpy":
        return cmd_sendpy(cfg, a)
    if a.cmd == "collect":
        return cmd_collect(cfg, a)
    return 2


if __name__ == "__main__":
    sys.exit(main())
