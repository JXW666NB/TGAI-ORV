# -*- coding: utf-8 -*-
"""V100 ops agent — 走 ntfy 队列的远程执行（不需要入站隧道/UU/SSH）。

在 V100 上常驻运行：
    C:\\Python311\\python.exe D:\\orv_ops\\v100_ops_agent.py --config D:\\orv_ops\\v100_ops_config.json --loop

协议（与 tools/v100_ops_client.py 配套）：
  * 本地 POST 到 cmd_topic（ntfy）：JSON {"k":"cmd","id":...,"token":...,"kind":"exec|py|ping|get",
    "code"/"cmd":..., "timeout":...}
  * agent 每 ~2s poll cmd_topic（poll=1&since=30s，按 id 去重）；校验 token 后执行；
  * 结果 JSON 字符串分块 POST 到 res_topic：{"k":"res","id":...,"seq":i,"n":n,"d":"<chunk>"}
  * 本地客户端按 id 重组。
只依赖标准库；ntfy 是唯一出站方向（V100 能连 GitHub 就能连它，需实测）。
"""
import argparse
import base64
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

AGENT_VERSION = "1.0"
MAX_OUT = 200 * 1024          # 单次结果 stdout/err 上限
CHUNK = 2200                  # ntfy 单条消息 JSON 的 data 分块字符数（< 4096 字节上限）


def _http(url, data=None, timeout=60, retries=2):
    last = None
    for i in range(retries + 1):
        try:
            req = urllib.request.Request(url, data=data,
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except Exception as e:  # noqa: BLE001
            last = e
            if i < retries:
                time.sleep(1.5)
    raise last


def _post_msg(base, topic, text, timeout=60):
    """POST 一条 ntfy 消息（body = text）。"""
    url = base.rstrip("/") + "/" + topic
    data = text.encode("utf-8") if isinstance(text, str) else text
    req = urllib.request.Request(url, data=data, method="POST",
                                 headers={"Content-Type": "text/plain; charset=utf-8",
                                          "Title": "v100ops"})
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


def _trunc(s):
    s = s if isinstance(s, str) else str(s)
    if len(s) > MAX_OUT:
        return s[:MAX_OUT] + "\n...[truncated %d chars]" % (len(s) - MAX_OUT)
    return s


def _run_cmd(cmd, timeout):
    t0 = time.time()
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, timeout=timeout,
                           cwd=os.environ.get("V100_OPS_CWD") or None)
        out = r.stdout.decode("utf-8", "replace")
        err = r.stderr.decode("utf-8", "replace")
        rc = r.returncode
    except subprocess.TimeoutExpired as e:
        out = (e.stdout or b"").decode("utf-8", "replace") if isinstance(e.stdout, (bytes, bytearray)) else (e.stdout or "")
        err = (e.stderr or b"").decode("utf-8", "replace") if isinstance(e.stderr, (bytes, bytearray)) else (e.stderr or "")
        rc = -9
        err += "\n[TIMEOUT after %ss]" % timeout
    return {"rc": rc, "out": _trunc(out), "err": _trunc(err), "sec": round(time.time() - t0, 2)}


def _run_py(code, timeout, workdir=None):
    t0 = time.time()
    fd, path = tempfile.mkstemp(prefix="v100ops_", suffix=".py")
    os.close(fd)
    try:
        with open(path, "w", encoding="utf-8", newline="") as f:
            f.write(code)
        env = dict(os.environ)
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONUTF8"] = "1"
        r = subprocess.run([sys.executable, "-X", "utf8", "-u", path], capture_output=True,
                           timeout=timeout, env=env, cwd=workdir or None)
        out = r.stdout.decode("utf-8", "replace")
        err = r.stderr.decode("utf-8", "replace")
        rc = r.returncode
    except subprocess.TimeoutExpired as e:
        out = (e.stdout or b"").decode("utf-8", "replace") if isinstance(e.stdout, (bytes, bytearray)) else (e.stdout or "")
        err = (e.stderr or b"").decode("utf-8", "replace") if isinstance(e.stderr, (bytes, bytearray)) else (e.stderr or "")
        rc = -9
        err += "\n[TIMEOUT after %ss]" % timeout
    finally:
        try:
            os.remove(path)
        except OSError:
            pass
    return {"rc": rc, "out": _trunc(out), "err": _trunc(err), "sec": round(time.time() - t0, 2)}


def _handle(msg, cfg):
    kind = msg.get("kind")
    timeout = int(msg.get("timeout", 120))
    timeout = max(1, min(timeout, 1800))
    if kind == "ping":
        return {"rc": 0, "out": "pong", "err": "", "host": os.environ.get("COMPUTERNAME", ""),
                "time": time.strftime("%Y-%m-%d %H:%M:%S"), "agent": AGENT_VERSION}
    if kind == "exec":
        return _run_cmd(msg.get("cmd", ""), timeout)
    if kind == "py":
        return _run_py(msg.get("code", ""), timeout, workdir=msg.get("cwd"))
    if kind == "get":
        p = msg.get("path", "")
        try:
            with open(p, "rb") as f:
                b = f.read(int(msg.get("limit", 1024 * 1024)))
            return {"rc": 0, "out": base64.b64encode(b).decode("ascii"), "err": "", "b64": True}
        except Exception as e:  # noqa: BLE001
            return {"rc": 1, "out": "", "err": "%s: %s" % (type(e).__name__, e)}
    if kind == "put":
        p = msg.get("path", "")
        raw = base64.b64decode(msg.get("b64", ""))
        try:
            os.makedirs(os.path.dirname(p) or ".", exist_ok=True)
            with open(p, "wb") as f:
                f.write(raw)
            return {"rc": 0, "out": "wrote %d bytes -> %s" % (len(raw), p), "err": ""}
        except Exception as e:  # noqa: BLE001
            return {"rc": 1, "out": "", "err": "%s: %s" % (type(e).__name__, e)}
    return {"rc": 2, "out": "", "err": "unknown kind %r" % (kind,)}


def _send_result(cfg, rid, res):
    base = cfg["ntfy"]
    topic = cfg["res_topic"]
    js = json.dumps({"rc": res.get("rc"), "out": res.get("out", ""), "err": res.get("err", ""),
                     "sec": res.get("sec"), "host": res.get("host"), "time": res.get("time"),
                     "agent": res.get("agent"), "b64": res.get("b64", False)}, ensure_ascii=False)
    n = max(1, (len(js) + CHUNK - 1) // CHUNK)
    for i in range(n):
        msg = {"k": "res", "id": rid, "seq": i, "n": n, "d": js[i * CHUNK:(i + 1) * CHUNK]}
        _post_msg(base, topic, json.dumps(msg, ensure_ascii=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--loop", action="store_true")
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--since", default="30s")
    ap.add_argument("--interval", type=float, default=2.0)
    a = ap.parse_args()
    with open(a.config, encoding="utf-8") as f:
        cfg = json.load(f)
    seen = set()
    # 启动时只处理最近 20s 的命令，避免重放旧命令
    if not a.loop:
        pass
    last_ok = time.time()
    while True:
        try:
            msgs = _poll(cfg["ntfy"], cfg["cmd_topic"], since=a.since, timeout=45)
            for j in msgs:
                mid = j.get("id")
                if mid in seen:
                    continue
                seen.add(mid)
                try:
                    m = json.loads(j.get("message") or "{}")
                except Exception:
                    continue
                if m.get("token") != cfg.get("token"):
                    continue
                rid = m.get("id") or mid
                res = _handle(m, cfg)
                _send_result(cfg, rid, res)
                last_ok = time.time()
            if len(seen) > 5000:
                seen = set(list(seen)[-2000:])
            if a.once:
                return 0
            if not a.loop:
                return 0
            time.sleep(max(0.2, a.interval))
        except Exception as e:  # noqa: BLE001
            # 网络抖动：不退出，继续试
            try:
                sys.stderr.write("[v100_ops_agent] poll error: %s: %s\n" % (type(e).__name__, str(e)[:200]))
                sys.stderr.flush()
            except Exception:
                pass
            if a.once:
                return 1
            time.sleep(max(2.0, a.interval))
    return 0


if __name__ == "__main__":
    sys.exit(main())
