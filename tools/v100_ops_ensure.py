# -*- coding: utf-8 -*-
"""V100 ops agent 的保活入口：agent 不在就把它拉起来（供 schtasks 每 5 分钟调用）。

    C:\\Python311\\python.exe D:\\orv_ops\\v100_ops_ensure.py

不重复启动：用 Win32_Process 命令行里是否含 v100_ops_agent.py 判断。
"""
import os
import subprocess
import sys

AGENT = r"D:\orv_r133\tools\v100_ops_agent.py"
CFG = r"D:\orv_ops\v100_ops_config.json"
OUT = r"D:\orv_ops\agent.out"
ERR = r"D:\orv_ops\agent.err"
PY = sys.executable


def _agent_running():
    ps = ("Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | "
          "Where-Object { $_.CommandLine -like '*v100_ops_agent.py*' } | "
          "Measure-Object | Select-Object -ExpandProperty Count")
    try:
        r = subprocess.run(["powershell", "-NoProfile", "-Command", ps],
                           capture_output=True, timeout=60)
        out = (r.stdout or b"").decode("utf-8", "replace").strip()
        return out not in ("", "0")
    except Exception:
        return False


def main():
    if _agent_running():
        return 0
    if not os.path.isfile(AGENT):
        sys.stderr.write("agent missing: %s\n" % AGENT)
        return 1
    try:
        os.makedirs(os.path.dirname(ERR), exist_ok=True)
        with open(OUT, "ab") as fo, open(ERR, "ab") as fe:
            subprocess.Popen([PY, AGENT, "--config", CFG, "--loop"],
                             stdout=fo, stderr=fe,
                             creationflags=0x00000008 | 0x00000200,  # DETACHED_PROCESS|CREATE_NEW_PROCESS_GROUP
                             close_fds=True)
        return 0
    except Exception as e:  # noqa: BLE001
        sys.stderr.write("start failed: %s\n" % e)
        return 1


if __name__ == "__main__":
    sys.exit(main())
