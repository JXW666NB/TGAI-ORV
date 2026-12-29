# -*- coding: utf-8 -*-
"""R249 — 后端隔离 CI 门禁：禁止扩展/算子模块裸用 CUDA。

## 为什么

R226–R242 的扩展算子/原生内核曾直接 `_cuda()`、`rt._ptr`、`.launch(`、
`_load_optional_module`，或直接 `from .native_kernels import ...`。接 ROCm /
Vulkan / CPU 参考后端时这些点会全部失效，而且新增一个算子就会多一处 CUDA
耦合。R243 加了能力契约、R249 加了 `ops_provider` 分派层；本脚本把「不再新增
裸 CUDA 用法」变成 CI 会红的门禁。

## 规则（扫描 `python/tgai_go/train/*.py`，只统计代码，注释/字符串不算）

  * `cuda_call`            直接调用 `_cuda()`（`def _cuda` 定义本身不算）
  * `cuda_import`          直接导入 cuda 模块 / `_cuda` 运行时
  * `raw_ptr`              直接访问设备指针 `._ptr`
  * `kernel_launch`        直接 `.launch(...)` 发射内核
  * `load_optional_module` 直接加载/编译 NVRTC 可选模块
  * `native_import`        直接 `import native_kernels`（绕过 `ops_provider`）

## Legacy allowlist（冻结基线，只许降不许升）

历史文件里已有的裸用法按「文件 × 规则 × 数量」冻结在 `LEGACY_ALLOWLIST`。
判定：
  * 未在 allowlist 的文件出现任何命中 → 违规（new_file）；
  * allowlist 文件某个规则实际数量 > 基线 → 违规（increase）；
  * 实际数量 < 基线 → 不算违规，但会列入 `stale`（请同步收紧基线，锁住收益）；
  * 已迁移模块（如 `functional_batch_r226.py`）必须零命中且不在 allowlist。

允许的基建例外：
  * `cuda.py` / `native_kernels.py` / `__init__.py` 是现有 CUDA 运行时/原生内核
    实现与旧核心路径，暂按基线冻结；
  * `ops_provider.py` 是 provider 网关自身，允许且仅允许 1 处懒导入
    `native_kernels`（`native_import=1`）。

## 用法

    python tools/check_backend_isolation.py            # 人读摘要；违规退出 1
    python tools/check_backend_isolation.py --json     # 机器可读报告
    python tools/check_backend_isolation.py --root DIR # 扫描 DIR/python/tgai_go/train

测试：`tests/test_backend_isolation_r249.py`（临时假文件验证能抓到新增裸用法、
ratchet 只许减不许增、已迁移模块零违规）。
"""

from __future__ import annotations

import argparse
import io
import json
import re
import sys
import tokenize
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
TRAIN_PARTS = ("python", "tgai_go", "train")
DEFAULT_TRAIN_DIR = REPO_ROOT.joinpath(*TRAIN_PARTS)


# ─────────────── 规则（顺序固定；JSON/摘要按此顺序）──────────────────────────
RULES = (
    (
        "cuda_call",
        re.compile(r"(?<!def )\b_cuda\s*\("),
        "直接调用 _cuda() 取 CUDA 运行时（应走 backend/ops_provider）",
    ),
    (
        "cuda_import",
        re.compile(
            r"(?:from\s+\.cuda\s+import\b"
            r"|from\s+tgai_go\.train\.cuda\s+import\b"
            r"|import\s+tgai_go\.train\.cuda\b"
            r"|from\s+\.\s+import\s+(?:[^\n]*\s)?_cuda\b"
            r"|from\s+\.\s+import\s+cuda\b"
            r"|from\s+tgai_go\.train\s+import\s+[^\n;]*\b_cuda\b"
            r"|from\s+tgai_go\.train\s+import\s+[^\n;]*\bcuda\b"
            r"|import_module\(\s*[\"']tgai_go\.train\.cuda[\"']\s*\)"
            r")"
        ),
        "直接导入 cuda 模块 / _cuda 运行时",
    ),
    (
        "raw_ptr",
        re.compile(r"\._ptr\b"),
        "直接访问设备指针 ._ptr",
    ),
    (
        "kernel_launch",
        re.compile(r"\.launch\s*\("),
        "直接 .launch(...) 发射内核",
    ),
    (
        "load_optional_module",
        re.compile(r"\b_load_optional_module\b"),
        "直接加载/编译 NVRTC 可选模块",
    ),
    (
        "native_import",
        re.compile(
            r"(?:from\s+\.native_kernels\s+import\b"
            r"|from\s+tgai_go\.train\.native_kernels\s+import\b"
            r"|import\s+tgai_go\.train\.native_kernels\b"
            r"|from\s+\.\s+import\s+native_kernels\b"
            r"|from\s+tgai_go\.train\s+import\s+[^\n;]*\bnative_kernels\b"
            r"|import_module\(\s*[\"']tgai_go\.train\.native_kernels[\"']\s*\)"
            r")"
        ),
        "直接 import native_kernels（绕过 ops_provider）",
    ),
)

RULE_IDS = tuple(r[0] for r in RULES)


# ─────────────── 冻结 legacy 基线（2026-12-29，R249）────────────────────────
#: 文件 → {规则: 允许的最大命中数}。ratchet：只许减不许增；减少后请同步收紧。
#: 注意：新文件默认 0（不在此表即违规）；不要在未评审的情况下往这里加条目。
LEGACY_ALLOWLIST = {
    "__init__.py": {"cuda_call": 89, "cuda_import": 3, "native_import": 1},
    "activation_extra.py": {"cuda_import": 3, "native_import": 1},
    "amp_api.py": {"cuda_call": 1, "cuda_import": 2},
    "amp_mlp.py": {"cuda_call": 1, "raw_ptr": 9, "kernel_launch": 5},
    "apilist.py": {"cuda_call": 1, "cuda_import": 1},
    "audio_ops.py": {"native_import": 10},
    "conv.py": {"cuda_call": 1, "native_import": 1},
    "cuda.py": {"raw_ptr": 537, "kernel_launch": 182, "load_optional_module": 2},
    "dist.py": {"cuda_call": 2, "cuda_import": 1, "kernel_launch": 2},
    "dist_nccl.py": {"cuda_call": 1},
    "dist_p2p.py": {"cuda_call": 2},
    "doctor.py": {"cuda_call": 5, "cuda_import": 2},
    "elementwise_math.py": {"cuda_call": 3, "cuda_import": 2},
    "functional_extra.py": {"cuda_import": 2},
    "graph_train.py": {"cuda_call": 1},
    "indexing.py": {"cuda_call": 3, "cuda_import": 12, "native_import": 1},
    "int8_adamw_gpu.py": {"cuda_call": 1},
    "int8_offload.py": {"cuda_call": 1},
    "interp.py": {"native_import": 1},
    "layer_graph.py": {"cuda_call": 1},
    "layers_extra.py": {"cuda_call": 1, "cuda_import": 1, "native_import": 2},
    "linalg_ops.py": {"cuda_import": 5},
    "misc_ops.py": {"cuda_import": 3},
    "multimodal_train.py": {"cuda_call": 1},
    "native_kernels.py": {"cuda_call": 3, "cuda_import": 1, "raw_ptr": 193,
                          "kernel_launch": 70, "load_optional_module": 1},
    "nn_ops.py": {"cuda_call": 1, "cuda_import": 2},
    "numeric_ops.py": {"cuda_import": 6},
    "ops_cuda.py": {"cuda_call": 1, "kernel_launch": 4},
    "ops_native.py": {"cuda_call": 1},
    # provider 网关自身：唯一允许的懒导入（调用时才 import native_kernels）。
    "ops_provider.py": {"native_import": 1},
    "opt_extra.py": {"cuda_call": 5, "cuda_import": 1},
    "opt_fp16mv.py": {"cuda_call": 1},
    "optim_polaris.py": {"cuda_call": 1, "cuda_import": 1},
    "pad.py": {"native_import": 1},
    "param_group.py": {"cuda_call": 2, "cuda_import": 2},
    "plugin.py": {"cuda_import": 1, "kernel_launch": 1},
    "qk_clip.py": {"cuda_call": 1},
    "qwen.py": {"cuda_call": 3},
    "redux_extra.py": {"cuda_call": 2, "cuda_import": 1},
    "shape_extra.py": {"native_import": 1},
    "shape_view.py": {"cuda_call": 2, "cuda_import": 2},
    "stats_ops.py": {"cuda_call": 6, "cuda_import": 9},
    "v27_train.py": {"cuda_call": 6, "cuda_import": 1},
    "v3_flash_op.py": {"cuda_call": 2},
    "v3_moe.py": {"cuda_call": 1},
    "v3_ops.py": {"cuda_call": 2},
    "v3_pretrain.py": {"cuda_call": 8},
    "v3_scatter.py": {"cuda_call": 1, "cuda_import": 1},
    "v3_train_cli.py": {"cuda_call": 3},
    "vision_video_ops.py": {"native_import": 5},
    "zero.py": {"cuda_call": 1, "raw_ptr": 7, "kernel_launch": 2},
}


# ─────────────── 扫描实现 ───────────────────────────────────────────────────

_BLANK_TOKENS = {tokenize.COMMENT, tokenize.STRING}
_FSTRING_MIDDLE = getattr(tokenize, "FSTRING_MIDDLE", None)
if isinstance(_FSTRING_MIDDLE, int):
    _BLANK_TOKENS.add(_FSTRING_MIDDLE)


def strip_non_code(source):
    """把注释/字符串字面量替换成空格（保留换行与代码位置），避免文档误报。

    f-string 的表达式部分仍按代码处理（3.12 起 tokenize 会单独产出表达式 token），
    所以 f"{rt._ptr(x)}" 仍会被抓到。tokenize 失败时退回原文（宁可多报）。
    """
    lines = source.splitlines(keepends=True)
    try:
        toks = list(tokenize.generate_tokens(io.StringIO(source).readline))
    except (tokenize.TokenError, IndentationError, SyntaxError):
        return source
    buf = [list(line) for line in lines]
    for tok in toks:
        if tok.type not in _BLANK_TOKENS:
            continue
        (sr, sc), (er, ec) = tok.start, tok.end
        for row in range(sr, er + 1):
            if row - 1 >= len(buf):
                continue
            line = buf[row - 1]
            c0 = sc if row == sr else 0
            c1 = ec if row == er else len(line)
            for i in range(c0, min(c1, len(line))):
                if line[i] not in ("\r", "\n"):
                    line[i] = " "
    return "".join("".join(line) for line in buf)


def scan_source(source):
    """扫描一段源码；返回 ``{rule_id: [行号, ...]}``（仅含命中的规则）。

    行号 1-based；同一行多次命中按次数重复记录（计数=列表长度）。
    """
    code = strip_non_code(source)
    hits = {}
    for rule_id, rx, _desc in RULES:
        found = []
        for m in rx.finditer(code):
            found.append(code.count("\n", 0, m.start()) + 1)
        if found:
            hits[rule_id] = found
    return hits


def _scan_train_dir(train_dir):
    train_dir = Path(train_dir)
    files = sorted(p for p in train_dir.iterdir() if p.is_file() and p.suffix == ".py")
    out = {}
    for p in files:
        src = p.read_text(encoding="utf-8")
        hits = scan_source(src)
        if hits:
            out[p.name] = hits
    return out, len(files)


def evaluate(train_dir, allowlist=None):
    """扫描 train_dir 并与 allowlist 做 ratchet 对比，返回结构化报告。"""
    allow = {str(f): {str(r): int(n) for r, n in rules.items()}
             for f, rules in dict(allowlist or {}).items()}
    file_hits, n_scanned = _scan_train_dir(train_dir)

    files = {}
    counts = {}
    for fname, hits in file_hits.items():
        files[fname] = {rid: {"count": len(lines), "lines": list(lines)}
                        for rid, lines in sorted(hits.items())}
        counts[fname] = {rid: len(lines) for rid, lines in sorted(hits.items())}

    violations = []
    stale = []
    for fname in sorted(set(counts) | set(allow)):
        actual = counts.get(fname, {})
        allowed = allow.get(fname, {})
        is_legacy = fname in allow
        for rid in RULE_IDS:
            a = int(actual.get(rid, 0))
            lim = int(allowed.get(rid, 0))
            if a > lim:
                violations.append({
                    "kind": "increase" if is_legacy else "new_file",
                    "file": fname,
                    "rule": rid,
                    "actual": a,
                    "allowed": lim,
                    "delta": a - lim,
                    "lines": list(file_hits.get(fname, {}).get(rid, [])),
                })
            elif a < lim:
                stale.append({
                    "kind": "stale",
                    "file": fname,
                    "rule": rid,
                    "actual": a,
                    "allowed": lim,
                })

    totals_by_rule = {}
    for rid in RULE_IDS:
        totals_by_rule[rid] = sum(len(h.get(rid, [])) for h in file_hits.values())
    legacy_by_rule = {}
    for rid in RULE_IDS:
        legacy_by_rule[rid] = sum(len(file_hits.get(f, {}).get(rid, [])) for f in allow)

    return {
        "ok": not violations,
        "train_dir": str(Path(train_dir)),
        "files_scanned": n_scanned,
        "rules": [{"id": rid, "pattern": rx.pattern, "description": desc}
                  for rid, rx, desc in RULES],
        "counts": counts,
        "files": files,
        "totals": {"all": sum(totals_by_rule.values()), "by_rule": totals_by_rule},
        "legacy": {
            "files": len(allow),
            "file_names": sorted(allow),
            "total": sum(legacy_by_rule.values()),
            "by_rule": legacy_by_rule,
        },
        "violations": violations,
        "stale": stale,
        "new_files_with_hits": sorted(f for f in counts if f not in allow),
    }


# ─────────────── CLI ────────────────────────────────────────────────────────


def _format_human(report):
    lines = []
    lines.append("[backend-isolation] %s — %d violation(s)"
                 % ("OK" if report["ok"] else "FAIL", len(report["violations"])))
    lines.append("scanned: %d files under %s" % (report["files_scanned"], report["train_dir"]))
    by = report["totals"]["by_rule"]
    lines.append("all hits: %d (%s)"
                 % (report["totals"]["all"],
                    ", ".join("%s=%d" % (rid, by.get(rid, 0)) for rid in RULE_IDS)))
    leg = report["legacy"]
    lby = leg["by_rule"]
    lines.append("legacy allowlist (frozen ratchet baseline): %d files / %d hits (%s)"
                 % (leg["files"], leg["total"],
                    ", ".join("%s=%d" % (rid, lby.get(rid, 0)) for rid in RULE_IDS)))
    rows = []
    for fname in leg["file_names"]:
        c = report["counts"].get(fname, {})
        total = sum(c.values())
        detail = ", ".join("%s=%d" % (rid, c[rid]) for rid in RULE_IDS if c.get(rid))
        rows.append((total, fname, detail))
    rows.sort(key=lambda item: (-item[0], item[1]))
    top = rows[:8]
    for total, fname, detail in top:
        lines.append("  %s: %d (%s)" % (fname, total, detail or "-"))
    rest = rows[8:]
    if rest:
        lines.append("  ... %d more legacy files: %d hits"
                     % (len(rest), sum(r[0] for r in rest)))
    if report["violations"]:
        lines.append("violations:")
        for v in report["violations"]:
            tag = "NEW" if v["kind"] == "new_file" else "INCREASE"
            lines.append("  %s %s: %s x%d (allowed %d, +%d) lines=%s"
                         % (tag, v["file"], v["rule"], v["actual"], v["allowed"],
                            v["delta"], v["lines"]))
    if report["stale"]:
        lines.append("stale allowlist entries (decrease OK; please tighten baseline):")
        for s in report["stale"][:20]:
            lines.append("  %s: %s allowed %d, actual %d"
                         % (s["file"], s["rule"], s["allowed"], s["actual"]))
        if len(report["stale"]) > 20:
            lines.append("  ... %d more" % (len(report["stale"]) - 20))
    lines.append("提示：新算子/扩展模块请经 ops_provider 调 provider；"
                 "不要在 allowlist 里新增条目（见 docs/BACKEND_PORTING.md）。")
    return "\n".join(lines)


def main(argv=None):
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:                   # noqa: BLE001
            pass
    ap = argparse.ArgumentParser(
        description="R249 后端隔离门禁：扫描扩展/算子模块裸用 CUDA，按冻结 legacy allowlist 做 ratchet。")
    ap.add_argument("--json", action="store_true", help="输出机器可读 JSON 报告")
    ap.add_argument("--root", default=None,
                    help="仓库根目录（默认脚本上一级）；扫描 <root>/python/tgai_go/train/*.py")
    args = ap.parse_args(argv)

    root = Path(args.root).resolve() if args.root else REPO_ROOT
    train_dir = root.joinpath(*TRAIN_PARTS)
    if not train_dir.is_dir():
        msg = "扫描目录不存在：%s" % train_dir
        if args.json:
            print(json.dumps({"ok": False, "error": msg, "train_dir": str(train_dir)},
                             ensure_ascii=False, indent=2))
        else:
            print("[backend-isolation] ERROR: " + msg, file=sys.stderr)
        return 2

    report = evaluate(train_dir, allowlist=LEGACY_ALLOWLIST)
    report["root"] = str(root)
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print(_format_human(report))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
