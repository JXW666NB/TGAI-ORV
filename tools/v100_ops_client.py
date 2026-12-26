# -*- coding: utf-8 -*-
"""V100 ops client — 本地通过 ntfy 队列给 V100 的 `v100_ops_agent.py` 发命令。

用法（config 默认读 ~/.v100_ops.json，或 --config，或环境变量 V100_OPS_CONFIG）：
    python tools/v100_ops_client.py ping
    python tools/v100_ops_client.py exec "nvidia-smi --query-gpu=name,memory.used --format=csv"
    python tools/v100_ops_client.py py  path/to/script.py
    python tools/v100_ops_client.py get /remote/file /local/file
    python tools/v100_ops_client.py put /local/file /remote/file
"""
import argparse
import base64
import json
import os
import sys
import time
import urllib.request
import uuid

CHUNK = 2200

# ntfy.sh 对每个 visitor(IP) 的 request token bucket：burst 60，之后 **每 5s 补 1 个**
# → 可持续 ~12 req/min。原 client 每 1.5s 就 poll 一次（~40/min）→ 把本地 IP 的桶打空 →
# 429 / RemoteDisconnected，即使 agent 回了结果 client 也看不到。
# 2026-12-26 22:xx：改为默认 8s 一次（7.5/min），与 agent 的 --interval 8 匹配。
_POLL_SLEEP = float(os.environ.get("V100_OPS_POLL_SLEEP", "8"))


def load_cfg(path=None):
    path = path or os.environ.get("V100_OPS_CONFIG") or os.path.expanduser("~/.v100_ops.json")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _http(url, data=None, timeout=60):
    req = urllib.request.Request(url, data=data,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def _post_msg(base, topic, text, timeout=60):
    req = urllib.request.Request(base.rstrip("/") + "/" + topic,
                                 data=text.encode("utf-8") if isinstance(text, str) else text,
                                 method="POST",
                                 headers={"Content-Type": "text/plain; charset=utf-8"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status


def _poll(base, topic, since="30s", timeout=45):
    url = "%s/%s/json?poll=1&since=%s" % (base.rstrip("/"), topic, since)
    raw = _http(url, timeout=timeout)
    out = []
    for line in raw.decode("utf-8", "replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            j = json.loads(line)
        except Exception:
            continue
        if j.get("event") == "message":
            out.append(j)
    return out


def send_and_collect(cfg, payload, wait=120.0, quiet=False):
    rid = uuid.uuid4().hex[:12]
    payload = dict(payload, k="cmd", id=rid, token=cfg["token"])
    _post_msg(cfg["ntfy"], cfg["cmd_topic"], json.dumps(payload, ensure_ascii=False))
    deadline = time.time() + wait
    chunks, total = {}, None
    seen = set()
    while time.time() < deadline:
        try:
            msgs = _poll(cfg["ntfy"], cfg["res_topic"], since="120s", timeout=45)
        except Exception as e:  # noqa: BLE001
            if not quiet:
                print("[client] poll err:", type(e).__name__, str(e)[:120], file=sys.stderr)
            time.sleep(max(5.0, _POLL_SLEEP))
            continue
        for j in msgs:
            mid = j.get("id")
            if mid in seen:
                continue
            seen.add(mid)
            try:
                m = json.loads(j.get("message") or "{}")
            except Exception:
                continue
            if m.get("k") != "res" or m.get("id") != rid:
                continue
            chunks[int(m["seq"])] = m["d"]
            total = int(m["n"])
        if total is not None and len(chunks) == total:
            break
        time.sleep(_POLL_SLEEP)
    if total is None or len(chunks) != total:
        return None
    js = "".join(chunks[i] for i in range(total))
    return json.loads(js)


def cmd_ping(cfg):
    r = send_and_collect(cfg, {"kind": "ping", "timeout": 30}, wait=60)
    print("PING:", json.dumps(r, ensure_ascii=False) if r else "TIMEOUT (agent 没回应)")
    return 0 if r and r.get("rc") == 0 else 1


def _print_result(r, show_out=True):
    if r is None:
        print("[client] TIMEOUT: 没有收到结果")
        return 1
    if show_out:
        if r.get("out"):
            print(r["out"].rstrip("\n"))
    if r.get("err"):
        print("[stderr]", r["err"].rstrip("\n")[:4000], file=sys.stderr)
    print("[rc=%s sec=%s]" % (r.get("rc"), r.get("sec")), file=sys.stderr)
    return 0 if r.get("rc") == 0 else 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("ping")
    pe = sub.add_parser("exec"); pe.add_argument("text"); pe.add_argument("--timeout", type=int, default=300); pe.add_argument("--wait", type=float, default=None)
    pp = sub.add_parser("py"); pp.add_argument("file"); pp.add_argument("--timeout", type=int, default=300); pp.add_argument("--wait", type=float, default=None)
    pg = sub.add_parser("get"); pg.add_argument("remote"); pg.add_argument("local")
    pu = sub.add_parser("put"); pu.add_argument("local"); pu.add_argument("remote")
    a = ap.parse_args()
    cfg = load_cfg(a.config)

    if a.cmd == "ping":
        return cmd_ping(cfg)

    if a.cmd == "exec":
        r = send_and_collect(cfg, {"kind": "exec", "cmd": a.text, "timeout": a.timeout},
                             wait=a.wait or (a.timeout + 60))
        return _print_result(r)

    if a.cmd == "py":
        code = open(a.file, encoding="utf-8").read()
        r = send_and_collect(cfg, {"kind": "py", "code": code, "timeout": a.timeout,
                                   "cwd": os.environ.get("V100_OPS_REMOTE_CWD")},
                             wait=a.wait or (a.timeout + 60))
        return _print_result(r)

    if a.cmd == "get":
        r = send_and_collect(cfg, {"kind": "get", "path": a.remote}, wait=120)
        if r is None or r.get("rc") != 0:
            return _print_result(r)
        data = base64.b64decode(r["out"])
        os.makedirs(os.path.dirname(os.path.abspath(a.local)), exist_ok=True)
        with open(a.local, "wb") as f:
            f.write(data)
        print("got %d bytes -> %s" % (len(data), a.local))
        return 0

    if a.cmd == "put":
        raw = open(a.local, "rb").read()
        r = send_and_collect(cfg, {"kind": "put", "path": a.remote,
                                   "b64": base64.b64encode(raw).decode("ascii")},
                             wait=180)
        return _print_result(r)
    return 2


if __name__ == "__main__":
    sys.exit(main())
