# -*- coding: utf-8 -*-
"""R249: CI 禁裸 CUDA 门禁 `tools/check_backend_isolation.py` 的测试。

守护点：
  1. 当前仓库通过（exit 0），输出 legacy 计数摘要，allowlist 与代码一致；
  2. 扫描器能抓到每类裸 CUDA 模式（_cuda()/._ptr/.launch/_load_optional_module/
     cuda_import/direct native_kernels import），但忽略注释/字符串里的同样文字；
  3. 新文件出现裸用法 → CLI 非 0 且 JSON 指出 new_file；allowlist 文件新增用量 →
     increase 违规；数量下降 → 允许（只许减不许增），并提示收紧基线；
  4. 已迁移模块 functional_batch_r226.py 零命中且不在 allowlist；provider 网关
     ops_provider.py 只允许唯一 1 处 native_kernels 懒导入。
"""
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
TOOL = REPO / "tools" / "check_backend_isolation.py"
TRAIN = REPO / "python" / "tgai_go" / "train"


def _load_tool():
    spec = importlib.util.spec_from_file_location("check_backend_isolation_r249", str(TOOL))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ci = _load_tool()


def _write_train(root, files):
    train = Path(root) / "python" / "tgai_go" / "train"
    train.mkdir(parents=True, exist_ok=True)
    for name, src in files.items():
        (train / name).write_bytes(src.encode("utf-8"))     # 固定 LF / UTF-8 无 BOM
    return train


def _run_cli(*args):
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    return subprocess.run(
        [sys.executable, "-X", "utf8", str(TOOL), *args],
        cwd=str(REPO), env=env, capture_output=True, text=True,
        encoding="utf-8", timeout=180,
    )


def _baseline_total():
    return sum(sum(rules.values()) for rules in ci.LEGACY_ALLOWLIST.values())


# ─────────────── 1. 当前仓库 / CLI ───────────────


def test_current_repo_passes_with_frozen_legacy_baseline():
    r = _run_cli("--json")
    assert r.returncode == 0, (r.stdout[-2000:], r.stderr)
    rep = json.loads(r.stdout)
    assert rep["ok"] is True
    assert rep["violations"] == []
    assert rep["legacy"]["files"] == len(ci.LEGACY_ALLOWLIST)
    assert rep["legacy"]["total"] <= _baseline_total()
    assert rep["totals"]["all"] == rep["legacy"]["total"]
    # ratchet：每个 allowlist 条目的实际计数不得超过基线；当前无超限
    for fname, rules in ci.LEGACY_ALLOWLIST.items():
        actual = rep["counts"].get(fname, {})
        for rid, allowed in rules.items():
            assert actual.get(rid, 0) <= allowed, (fname, rid, actual.get(rid, 0), allowed)
    # 核心运行时仍被跟踪（可复核；数量只许降）
    for fname in ("cuda.py", "native_kernels.py", "__init__.py"):
        assert fname in ci.LEGACY_ALLOWLIST and fname in rep["counts"]
    assert rep["counts"]["cuda.py"]["raw_ptr"] <= 537
    assert rep["counts"]["cuda.py"]["kernel_launch"] <= 182
    assert rep["counts"]["native_kernels.py"]["load_optional_module"] <= 1
    assert rep["totals"]["by_rule"]["native_import"] <= 25


def test_cli_human_summary_outputs_legacy_counts():
    rep = ci.evaluate(ci.DEFAULT_TRAIN_DIR, ci.LEGACY_ALLOWLIST)
    r = _run_cli()
    assert r.returncode == 0, r.stderr
    out = r.stdout
    assert "[backend-isolation] OK" in out
    assert "legacy allowlist" in out
    assert "cuda.py: %d" % sum(rep["counts"]["cuda.py"].values()) in out
    assert "native_kernels.py: %d" % sum(rep["counts"]["native_kernels.py"].values()) in out
    assert "%d files / %d hits" % (rep["legacy"]["files"], rep["legacy"]["total"]) in out
    assert "提示：" in out


def test_cli_missing_train_dir_errors(tmp_path):
    r = _run_cli("--root", str(tmp_path / "no-such-repo"), "--json")
    assert r.returncode == 2
    rep = json.loads(r.stdout)
    assert rep["ok"] is False and "扫描目录不存在" in rep["error"]


# ─────────────── 2. 扫描规则：抓新增、忽略注释/字符串 ───────────────


def test_scanner_catches_every_rule_in_fake_source():
    src = (
        "from . import _cuda\n"
        "from .cuda import runtime\n"
        "from .native_kernels import unary\n"
        "def f(rt, buf):\n"
        "    rt = _cuda()\n"
        "    p = rt._ptr(buf)\n"
        "    rt.launch('k', (1, 1, 1), (1, 1, 1), [])\n"
        "    rt._load_optional_module('src', 'k')\n"
        "    return p\n"
    )
    hits = ci.scan_source(src)
    for rid in ("cuda_call", "cuda_import", "raw_ptr", "kernel_launch",
                "load_optional_module", "native_import"):
        assert rid in hits and len(hits[rid]) >= 1, (rid, hits)
    assert hits["cuda_call"] == [5]
    assert hits["raw_ptr"] == [6]
    assert hits["kernel_launch"] == [7]
    assert hits["load_optional_module"] == [8]


def test_scanner_ignores_comments_and_string_literals():
    src = (
        '"""_cuda() rt._ptr .launch( _load_optional_module '
        'from .native_kernels import unary from .cuda import x"""\n'
        "# _cuda(); rt._ptr(x); rt.launch(...); from .native_kernels import unary\n"
        "x = 'rt._ptr(0)'\n"
        "y = '_cuda()'\n"
        "z = 1\n"
    )
    assert ci.scan_source(src) == {}


def test_scanner_counts_multiple_hits_and_fstring_expressions():
    src = "def f():\n    return _cuda() + _cuda()\n"
    assert ci.scan_source(src)["cuda_call"] == [2, 2]
    fsrc = 'def g(rt):\n    return f"{rt._ptr(0)}"\n'
    assert "raw_ptr" in ci.scan_source(fsrc)
    # 函数定义本身（def _cuda）不算裸调用
    assert ci.scan_source("def _cuda():\n    return 1\n") == {}


# ─────────────── 3. 新文件 / ratchet ───────────────


def test_new_file_with_bare_cuda_fails_cli(tmp_path):
    _write_train(tmp_path, {
        "clean_ops.py": "def add(a, b):\n    return a + b\n",
        "new_bare_ops.py": (
            "from . import _cuda\n"
            "from .native_kernels import unary\n"
            "def f(rt):\n"
            "    rt = _cuda()\n"
            "    return rt._ptr(0)\n"
        ),
    })
    r = _run_cli("--root", str(tmp_path), "--json")
    assert r.returncode == 1, (r.returncode, r.stderr)
    rep = json.loads(r.stdout)
    assert rep["ok"] is False
    v = {(x["file"], x["rule"], x["kind"]) for x in rep["violations"]}
    assert ("new_bare_ops.py", "cuda_call", "new_file") in v
    assert ("new_bare_ops.py", "cuda_import", "new_file") in v
    assert ("new_bare_ops.py", "raw_ptr", "new_file") in v
    assert ("new_bare_ops.py", "native_import", "new_file") in v
    assert all(x["file"] == "new_bare_ops.py" for x in rep["violations"])
    assert "new_bare_ops.py" in rep["new_files_with_hits"]
    assert "clean_ops.py" not in rep["counts"]

    # 人读模式同样非 0、并且点出 NEW 文件
    r2 = _run_cli("--root", str(tmp_path))
    assert r2.returncode == 1
    assert "FAIL" in r2.stdout and "NEW new_bare_ops.py" in r2.stdout


def test_allowlisted_file_increase_fails_and_decrease_is_allowed(tmp_path):
    allow = {"legacy_ops.py": {"cuda_call": 1, "cuda_import": 1, "native_import": 1}}
    base_src = (
        "from . import _cuda\n"
        "from .native_kernels import unary\n"
        "def f():\n"
        "    return _cuda()\n"
    )
    train = _write_train(tmp_path, {"legacy_ops.py": base_src})
    rep = ci.evaluate(train, allow)
    assert rep["ok"] is True and rep["violations"] == [] and rep["stale"] == []

    # 新增一处 _cuda() → 超过基线 → 违规
    _write_train(tmp_path, {"legacy_ops.py": base_src.replace("return _cuda()",
                                                              "return _cuda() + _cuda()")})
    rep = ci.evaluate(train, allow)
    assert rep["ok"] is False
    inc = [x for x in rep["violations"] if x["rule"] == "cuda_call"][0]
    assert inc["kind"] == "increase"
    assert inc["actual"] == 2 and inc["allowed"] == 1 and inc["delta"] == 1
    assert inc["lines"] == [4, 4]

    # 减少用法 → 允许（只许减不许增）；allowlist 未收紧则列入 stale 提示
    _write_train(tmp_path, {"legacy_ops.py": (
        "from . import _cuda\n"
        "def f():\n"
        "    return _cuda()\n"
    )})
    rep = ci.evaluate(train, allow)
    assert rep["ok"] is True and rep["violations"] == []
    stale = {(s["file"], s["rule"]): (s["allowed"], s["actual"]) for s in rep["stale"]}
    assert stale[("legacy_ops.py", "native_import")] == (1, 0)


def test_allowlist_file_gaining_new_rule_fails(tmp_path):
    allow = {"legacy_ops.py": {"cuda_call": 1}}
    train = _write_train(tmp_path, {"legacy_ops.py": "from . import _cuda\nx = _cuda()\n"})
    rep = ci.evaluate(train, allow)
    assert rep["ok"] is False
    kinds = {(x["rule"], x["kind"], x["allowed"]) for x in rep["violations"]}
    assert ("cuda_import", "increase", 0) in kinds
    assert ("cuda_call", "increase", 1) not in kinds


# ─────────────── 4. 已迁移模块 / allowlist 完整性 ───────────────


def test_migrated_module_is_clean_and_not_allowlisted():
    src = (TRAIN / "functional_batch_r226.py").read_text(encoding="utf-8")
    assert ci.scan_source(src) == {}, ci.scan_source(src)
    assert "functional_batch_r226.py" not in ci.LEGACY_ALLOWLIST
    assert "native_kernels" not in src
    assert "ops_provider" in src


def test_provider_gateway_only_has_single_sanctioned_lazy_import():
    src = (TRAIN / "ops_provider.py").read_text(encoding="utf-8")
    hits = ci.scan_source(src)
    assert set(hits) == {"native_import"}, hits
    assert len(hits["native_import"]) == 1
    assert ci.LEGACY_ALLOWLIST.get("ops_provider.py") == {"native_import": 1}


def test_allowlist_entries_are_well_formed_and_exist():
    for fname, rules in ci.LEGACY_ALLOWLIST.items():
        assert (TRAIN / fname).is_file(), "allowlist 里的文件不存在：%s" % fname
        assert rules, fname
        for rid, allowed in rules.items():
            assert rid in ci.RULE_IDS, (fname, rid)
            assert isinstance(allowed, int) and allowed > 0, (fname, rid, allowed)
