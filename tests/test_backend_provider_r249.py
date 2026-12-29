# -*- coding: utf-8 -*-
"""R249: 扩展算子后端 provider 分派层 + functional_batch_r226 迁移。

守护点：
  1. `native.*` 23 个 native_kernels 公开入口全部登记为 cuda provider
     （caps 要求 native_kernels；懒包装，导入/解析/诊断不 import native_kernels）；
  2. cuda-like fake（caps 齐）能解析到 provider；numpy_ref（无该能力）回退返回 None，
     strict 模式抛带原因/修法的 ProviderError；
  3. 活动后端语义与 TG_BACKEND / backend.get 同源；非 CUDA 活动后端绝不会静默
     复用 cuda provider（即使 fake cuda-like 能力表全 True，后端名不是 cuda 也不命中）；
  4. 按 dtype / caps / min_cc-max_cc / prio 注册-解析；未知 op 回退/严格报错；
  5. 迁移后的 functional_batch_r226 不再直接 import native_kernels，CUDA 路径经
     ops_provider，CPU 路径行为不变且完全不依赖 provider；
  6. 诊断 list_ops/providers/report 与 backend 导出别名可用、可 JSON 序列化。
"""
import ast
import inspect
import json
import os
import subprocess
import sys
import types

import numpy as np
import pytest

import tgai_go.train as T
from tgai_go.train import backend, dispatch, ops_provider
from tgai_go.train import functional_batch_r226 as FB
from tgai_go.train.backends import numpy_ref

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY_ROOT = os.path.join(REPO, "python")
NATIVE_MODULE = "tgai_go.train.native_kernels"


class _CudaLike:
    """最小 CUDA-like 实例：只用于能力探测/解析，不执行任何 CUDA 调用。"""

    name = "cuda-like"
    ready = True
    arch = (7, 0)

    def _fp16_state(self):
        return {"on": True}

    def _sgemm_f16(self, *a, **k):
        return None

    def _load_optional_module(self, *a, **k):
        return None

    def launch(self, *a, **k):
        return None

    def empty(self, *a, **k):
        return None

    def ensure_attn_nop(self, *a, **k):
        return None

    def moe_topk(self, *a, **k):
        return None

    def grouped_nn(self, *a, **k):
        return None

    def grouped_nt(self, *a, **k):
        return None

    def grouped_tn(self, *a, **k):
        return None


@pytest.fixture(autouse=True)
def _cpu_default():
    T.set_default_device("cpu")
    yield
    T.set_default_device("cpu")


@pytest.fixture
def backend_env(monkeypatch):
    """允许测试注册临时后端 / 改 TG_BACKEND，并在结束时恢复注册表与活动缓存。"""
    saved_registry = dict(backend._REGISTRY)
    yield monkeypatch
    monkeypatch.delenv("TG_BACKEND", raising=False)
    backend._REGISTRY.clear()
    backend._REGISTRY.update(saved_registry)
    backend.reset()


# ─────────────── 1. native provider 登记与懒加载 ───────────────


def test_native_entries_cover_all_public_kernel_entrypoints():
    from tgai_go.train import native_kernels as NK

    public = sorted(
        n for n in NK.__all__
        if inspect.isfunction(getattr(NK, n, None)) and n not in ("native_ready", "native_status")
    )
    assert sorted(ops_provider.NATIVE_ENTRIES) == public
    assert len(ops_provider.NATIVE_ENTRIES) == 23


def test_native_providers_registered_as_lazy_cuda_providers():
    native = [p for p in ops_provider.providers() if p["source"] == "native_kernels"]
    assert len(native) == len(ops_provider.NATIVE_ENTRIES)
    for p in native:
        assert p["backend"] == "cuda"
        assert p["op"] == "native." + p["entry"]
        assert p["caps"] == {"native_kernels": True}
        assert p["dtype"] is None
        assert p["lazy"] is True
        assert p["prio"] == 0
    for be in ("numpy_ref", "vulkan", "cpu", "cuda_fake_r249"):
        assert [p for p in ops_provider.providers(backend=be) if p["source"] == "native_kernels"] == []


def test_import_and_resolve_do_not_eager_import_native_kernels():
    code = (
        "import sys\n"
        "from tgai_go.train import backend, ops_provider\n"
        "assert 'tgai_go.train.native_kernels' not in sys.modules, 'eager import on backend import'\n"
        "fn = ops_provider.resolve('native.unary', 'cuda', caps={'native_kernels': True}, strict=True)\n"
        "assert callable(fn)\n"
        "assert 'tgai_go.train.native_kernels' not in sys.modules, 'resolve imported native_kernels'\n"
        "assert any(p['source'] == 'native_kernels' for p in ops_provider.providers())\n"
        "assert 'tgai_go.train.native_kernels' not in sys.modules, 'diagnostics imported native_kernels'\n"
        "print('LAZY_OK')\n"
    )
    env = os.environ.copy()
    env.pop("TG_BACKEND", None)
    env["PYTHONPATH"] = PY_ROOT + os.pathsep + env.get("PYTHONPATH", "")
    r = subprocess.run([sys.executable, "-X", "utf8", "-c", code], cwd=REPO, env=env,
                       capture_output=True, text=True, encoding="utf-8", timeout=180)
    assert r.returncode == 0, (r.stdout, r.stderr)
    assert "LAZY_OK" in r.stdout


# ─────────────── 2. cuda-like vs numpy_ref：解析 / strict / 回退 ───────────────


def test_cuda_like_caps_resolve_native_provider_and_cpu_call_returns_none():
    caps = backend.capabilities(_CudaLike())
    assert caps["native_kernels"] is True
    fn = ops_provider.resolve("native.unary", "cuda", caps=caps, strict=True)
    assert callable(fn)
    assert getattr(fn, "_ops_provider_entry", None) == "unary"
    assert getattr(fn, "_ops_provider_lazy", False) is True
    # 懒包装真正调用时才导入 native_kernels；CPU 张量不是 CUDA → 原生入口返回 None。
    x = T.tensor(np.array([-1.0, 0.5], np.float32))
    assert fn("relu6", x) is None
    assert NATIVE_MODULE in sys.modules


def test_numpy_ref_caps_fallback_none_and_strict_explains():
    caps = backend.capabilities(numpy_ref.make())
    assert caps["native_kernels"] is False
    assert ops_provider.resolve("native.unary", "numpy_ref", caps=caps) is None
    with pytest.raises(ops_provider.ProviderError) as ei:
        ops_provider.resolve("native.unary", "numpy_ref", caps=caps, strict=True)
    msg = str(ei.value)
    assert "native.unary" in msg and "numpy_ref" in msg
    assert "cuda" in msg and "跨后端" in msg
    assert "register_provider" in msg and "回退" in msg


def test_native_capability_false_is_gated_on_cuda_like_backend():
    caps = backend.capabilities(_CudaLike())
    caps["native_kernels"] = False
    assert ops_provider.resolve("native.unary", "cuda", caps=caps) is None
    with pytest.raises(ops_provider.ProviderError) as ei:
        ops_provider.resolve("native.unary", "cuda", caps=caps, strict=True)
    msg = str(ei.value)
    assert "native.unary" in msg and "native_kernels" in msg and "不满足" in msg


# ─────────────── 3. 活动后端语义（TG_BACKEND / backend.get 同源） ───────────────


def test_active_backend_numpy_ref_follows_tg_backend(backend_env):
    m = backend_env
    backend.register("numpy_ref_r249", numpy_ref.make, replace=True)
    backend.reset()
    m.setenv("TG_BACKEND", "numpy_ref_r249")

    assert backend.selected_name() == "numpy_ref_r249"
    assert ops_provider.resolve("native.unary") is None
    with pytest.raises(ops_provider.ProviderError) as ei:
        ops_provider.resolve("native.unary", strict=True)
    msg = str(ei.value)
    assert "numpy_ref_r249" in msg and "native.unary" in msg and "cuda" in msg

    rep = ops_provider.report()
    assert rep["active_backend"] == "numpy_ref_r249"
    assert rep["instance"] == "numpy_ref"
    assert rep["caps"]["native_kernels"] is False
    assert rep["arch"] is None


def test_active_fake_cuda_like_is_not_silently_routed_to_cuda_provider(backend_env):
    m = backend_env
    backend.register("cuda_fake_r249", _CudaLike, replace=True)
    backend.reset()
    m.setenv("TG_BACKEND", "cuda_fake_r249")

    rep = ops_provider.report()
    assert rep["active_backend"] == "cuda_fake_r249"
    assert rep["instance"] == "cuda-like"
    assert rep["caps"]["native_kernels"] is True       # 能力表全 True ...
    assert rep["arch"] == (7, 0)

    # ... 但 native.* 只登记在 backend="cuda" 上：后端名不匹配 → 不静默跨后端复用。
    assert ops_provider.resolve("native.unary") is None
    with pytest.raises(ops_provider.ProviderError) as ei:
        ops_provider.resolve("native.unary", strict=True)
    msg = str(ei.value)
    assert "cuda_fake_r249" in msg and "cuda" in msg

    # 为这个 fake 后端登记自己的 provider（caps 由活动实例派生）即可正常解析。
    fn = lambda x: ("fake", x)                         # noqa: E731
    ops_provider.register_provider("test_r249.fake_only", "cuda_fake_r249", fn,
                                   caps={"native_kernels": True})
    assert ops_provider.resolve("test_r249.fake_only") is fn
    assert ops_provider.resolve("test_r249.fake_only", caps={}) is None


# ─────────────── 4. 注册/解析：dtype / caps / cc / prio / 错误 ───────────────


def _tag(tag):
    return lambda *a, **k: tag


def test_provider_registration_gates_dtype_caps_priority():
    be = "cuda_fake_r249"
    ops_provider.register_provider("test_r249.gated", be, _tag("fp16"),
                                   caps={"native_kernels": True}, dtype="fp16", prio=10)
    ops_provider.register_provider("test_r249.gated", be, _tag("fast"),
                                   caps={"native_kernels": True, "async_copy": True}, prio=20)
    ops_provider.register_provider("test_r249.gated", be, _tag("slow"), caps={}, prio=0)
    ops_provider.register_provider("test_r249.gated", "*", _tag("wild"), prio=-1)

    def get(caps, **kw):
        return ops_provider.resolve("test_r249.gated", be, caps=caps, **kw)

    assert get({"native_kernels": True}, dtype="fp16")() == "fp16"
    assert get({"native_kernels": True}, dtype="fp32")() == "slow"
    assert get({"native_kernels": True, "async_copy": True}, dtype="fp32")() == "fast"
    assert get({"native_kernels": True, "async_copy": True}, dtype="fp16")() == "fast"
    assert get({})() == "slow"
    assert get({"native_kernels": True}, dtype="fp16", arch=(9, 0))() == "fp16"
    # 通配回退对任意后端生效
    assert ops_provider.resolve("test_r249.gated", "vulkan", caps={})() == "wild"


def test_provider_registration_gates_compute_capability():
    be = "cuda_fake_r249"
    ops_provider.register_provider("test_r249.cc", be, _tag("old"),
                                   caps={}, max_cc=(6, 2), prio=10)
    ops_provider.register_provider("test_r249.cc", be, _tag("new"),
                                   caps={}, min_cc=(8, 0), prio=20)
    ops_provider.register_provider("test_r249.cc", be, _tag("any"), caps={}, prio=0)
    get = lambda arch: ops_provider.resolve("test_r249.cc", be, caps={}, arch=arch)()
    assert get((6, 2)) == "old"
    assert get((7, 0)) == "any"
    assert get((9, 0)) == "new"
    assert get(None) == "any"
    # 缺 arch 时带 cc 约束的实现不参与分派（strict 报错会说明计算能力）
    ops_provider.register_provider("test_r249.cc_only", be, _tag("new"),
                                   caps={}, min_cc=(8, 0))
    with pytest.raises(ops_provider.ProviderError) as ei:
        ops_provider.resolve("test_r249.cc_only", be, caps={}, arch=(7, 0), strict=True)
    assert "计算能力" in str(ei.value)


def test_dtype_mismatch_strict_error_mentions_dtype():
    be = "cuda_fake_r249"
    ops_provider.register_provider("test_r249.only_fp16", be, _tag("fp16"), dtype="fp16")
    assert ops_provider.resolve("test_r249.only_fp16", be, caps={}, dtype="fp32") is None
    with pytest.raises(ops_provider.ProviderError) as ei:
        ops_provider.resolve("test_r249.only_fp16", be, caps={}, dtype="fp32", strict=True)
    msg = str(ei.value)
    assert "fp16" in msg and "fp32" in msg


def test_unknown_op_fallback_and_strict_error():
    assert ops_provider.resolve("test_r249.never_registered", "cuda", caps={}) is None
    with pytest.raises(ops_provider.ProviderError) as ei:
        ops_provider.resolve("test_r249.never_registered", "cuda", caps={}, strict=True)
    msg = str(ei.value)
    assert "test_r249.never_registered" in msg
    assert "没有任何后端登记" in msg
    assert "register_provider" in msg


def test_register_provider_validates_arguments():
    with pytest.raises(ValueError):
        ops_provider.register_provider("", "cuda", _tag("x"))
    with pytest.raises(ValueError):
        ops_provider.register_provider("test_r249.bad", "", _tag("x"))
    with pytest.raises(dispatch.DispatchError):
        ops_provider.register_provider("test_r249.bad", "cuda", "not-callable")


def test_dispatch_clear_self_heals_builtin_native_providers():
    dispatch.clear()
    assert dispatch.available("native.unary", "cuda") == 0
    fn = ops_provider.resolve("native.unary", "cuda", caps={"native_kernels": True}, strict=True)
    assert callable(fn)
    assert dispatch.available("native.unary", "cuda") == 1
    assert len([p for p in ops_provider.providers() if p["source"] == "native_kernels"]) \
        == len(ops_provider.NATIVE_ENTRIES)


# ─────────────── 5. 迁移模块 functional_batch_r226 ───────────────


def _migrated_module_path():
    return os.path.join(REPO, "python", "tgai_go", "train", "functional_batch_r226.py")


def test_migrated_module_no_longer_imports_native_kernels():
    src = open(_migrated_module_path(), encoding="utf-8").read()
    tree = ast.parse(src)
    bad = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            if (node.module or "").endswith("native_kernels"):
                bad.append(("from", node.module, node.lineno))
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.endswith("native_kernels"):
                    bad.append(("import", alias.name, node.lineno))
    assert not bad, "迁移模块仍直接 import native_kernels: %s" % (bad,)
    assert "native_kernels" not in src
    assert "ops_provider" in src
    # 运行环境里也不应残留旧的模块级别名
    for old in ("_native_unary", "_native_glu", "_native_pad"):
        assert not hasattr(FB, old), old


def test_migrated_module_routes_cuda_paths_through_ops_provider(monkeypatch):
    calls = []
    sentinel = object()

    def fake_resolve(op_name, backend=None, **kwargs):
        calls.append(("resolve", op_name, backend, tuple(sorted(kwargs.items()))))

        def provider(*args, **kw):
            calls.append(("call", op_name, args, kw))
            return sentinel

        return provider

    monkeypatch.setattr(ops_provider, "resolve", fake_resolve)

    def fake_cuda(arr):
        """CPU Tensor + 伪 cuda 标记与形状缓冲（只让设备/ndim 判断走 CUDA 分支）。"""
        t = T.tensor(np.asarray(arr, np.float32))
        t.device = "cuda"
        t._gpu_raw = types.SimpleNamespace(shape=tuple(np.asarray(arr).shape),
                                            n=int(np.asarray(arr).size), dtype=np.float32)
        return t

    x = fake_cuda([-8., -6., -2.5, -0.5, 0., 0.5, 2.5, 6., 8.])
    assert FB.hardsigmoid(x) is sentinel
    assert FB.hardswish(x) is sentinel
    assert FB.softsign(x) is sentinel
    assert FB.reciprocal(x) is sentinel
    assert FB.threshold(x, 0.5, -1.0) is sentinel
    assert [c[1] for c in calls if c[0] == "resolve"] == ["native.unary"] * 5
    assert [c[2][0] for c in calls if c[0] == "call"] == [
        "hardsigmoid", "hardswish", "softsign", "reciprocal", "threshold"]
    thr = [c for c in calls if c[0] == "call" and c[2][0] == "threshold"][0]
    assert thr[2][1] is x and thr[3] == {"thr": 0.5, "value": -1.0}
    # resolve 是回退模式：不传 strict，由调用方处理 None
    assert all(c[3] == () for c in calls if c[0] == "resolve")

    del calls[:]
    g = fake_cuda(np.arange(12, dtype=np.float32).reshape(2, 6))
    assert FB.glu(g, dim=-1) is sentinel
    assert calls[0][1] == "native.glu"
    glu_call = calls[1]
    assert glu_call[0] == "call" and glu_call[2][0] is g and glu_call[2][1] == 1

    del calls[:]
    p = fake_cuda(np.arange(36, dtype=np.float32).reshape(2, 2, 3, 3))
    assert FB.reflection_pad1d(p, (1, 1)) is sentinel
    assert calls[0][1] == "native.pad"
    pad_call = calls[1]
    assert pad_call[2] == (p, (1, 1), "reflect")


def test_migrated_module_cpu_behavior_unchanged_and_provider_independent(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("CPU 路径不应调用 ops_provider.resolve")

    monkeypatch.setattr(ops_provider, "resolve", boom)

    x = np.array([-8., -6., -3., -0.5, 0., 0.5, 3., 6., 8.], np.float32)
    t = T.tensor(x, requires_grad=True)
    y = FB.hardsigmoid(t)
    np.testing.assert_allclose(y.to_numpy(), np.clip((x + 3.0) / 6.0, 0.0, 1.0),
                               rtol=1e-6, atol=1e-7)
    y.sum().backward()
    expected_g = np.where((x > -3.0) & (x < 3.0), 1.0 / 6.0, 0.0).astype(np.float32)
    np.testing.assert_allclose(np.asarray(t.grad, np.float32), expected_g, rtol=1e-6, atol=1e-7)

    t2 = T.tensor(x, requires_grad=True)
    y2 = FB.hardswish(t2)
    np.testing.assert_allclose(y2.to_numpy(), x * np.clip((x + 3.0) / 6.0, 0.0, 1.0),
                               rtol=1e-6, atol=1e-7)
    y2.sum().backward()
    expected_d = np.where(x <= -3.0, 0.0, np.where(x >= 3.0, 1.0, (2.0 * x + 3.0) / 6.0))
    np.testing.assert_allclose(np.asarray(t2.grad, np.float32),
                               expected_d.astype(np.float32), rtol=1e-6, atol=1e-7)

    t3 = T.tensor(x)
    np.testing.assert_allclose(FB.softsign(t3).to_numpy(), x / (1.0 + np.abs(x)),
                               rtol=1e-6, atol=1e-7)
    r = np.array([1., 2., -4., 0.5], np.float32)
    np.testing.assert_allclose(FB.reciprocal(T.tensor(r)).to_numpy(), 1.0 / r,
                               rtol=1e-6, atol=1e-7)

    thr_x = np.array([-2., -0.5, 0., 0.5, 1., 2., 3.], np.float32)
    np.testing.assert_array_equal(FB.threshold(T.tensor(thr_x), 0.5, -1.0).to_numpy(),
                                  np.where(thr_x > 0.5, thr_x, -1.0).astype(np.float32))

    rng = np.random.default_rng(0)
    gx = rng.normal(size=(2, 4, 6)).astype(np.float32)
    g = T.tensor(gx, requires_grad=True)
    gy = FB.glu(g, dim=-1).to_numpy()
    a, b = gx[..., :3], gx[..., 3:]
    sig = 1.0 / (1.0 + np.exp(-b))
    np.testing.assert_allclose(gy, a * sig, rtol=1e-6, atol=1e-7)

    x1 = np.array([1., 2., 3., 4.], np.float32).reshape(1, 1, 4)
    np.testing.assert_array_equal(
        FB.reflection_pad1d(T.tensor(x1), (2, 1)).to_numpy(),
        np.pad(x1, ((0, 0), (0, 0), (2, 1)), mode="reflect"))
    np.testing.assert_array_equal(
        FB.replication_pad1d(T.tensor(x1), (2, 1)).to_numpy(),
        np.pad(x1, ((0, 0), (0, 0), (2, 1)), mode="edge"))

    x2 = np.arange(2 * 2 * 3 * 4, dtype=np.float32).reshape(2, 2, 3, 4)
    np.testing.assert_array_equal(
        FB.reflection_pad2d(T.tensor(x2), (1, 1, 1, 1)).to_numpy(),
        np.pad(x2, ((0, 0), (0, 0), (1, 1), (1, 1)), mode="reflect"))
    np.testing.assert_array_equal(
        FB.replication_pad2d(T.tensor(x2), (1, 1, 1, 1)).to_numpy(),
        np.pad(x2, ((0, 0), (0, 0), (1, 1), (1, 1)), mode="edge"))

    xp = np.arange(2 * 2 * 4 * 4, dtype=np.float32).reshape(2, 2, 4, 4)
    np.testing.assert_allclose(
        FB.adaptive_avg_pool2d(T.tensor(xp), (2, 2)).to_numpy(),
        xp.reshape(2, 2, 2, 2, 2, 2).mean(axis=(3, 5)), rtol=1e-6, atol=1e-7)


def test_migrated_module_cpu_behavior_under_numpy_ref_active_backend(backend_env):
    m = backend_env
    backend.register("numpy_ref_r249", numpy_ref.make, replace=True)
    backend.reset()
    m.setenv("TG_BACKEND", "numpy_ref_r249")
    x = T.tensor(np.array([-2., 0., 2.], np.float32), requires_grad=True)
    y = FB.hardsigmoid(x)
    np.testing.assert_allclose(y.to_numpy(), np.array([1.0 / 6.0, 0.5, 5.0 / 6.0], np.float32),
                               rtol=1e-6, atol=1e-7)
    y.sum().backward()
    assert np.asarray(x.grad, np.float32).shape == (3,)


# ─────────────── 6. 诊断与 backend 导出 ───────────────


def test_diagnostics_exports_and_report_is_json_serializable():
    assert backend.ops_provider is ops_provider
    assert backend.register_provider is ops_provider.register_provider
    assert backend.resolve_provider is ops_provider.resolve_provider
    assert backend.require_provider is ops_provider.require_provider
    assert backend.list_ops is ops_provider.list_ops
    assert backend.providers is ops_provider.providers
    assert backend.provider_report is ops_provider.report

    ops = ops_provider.list_ops()
    for entry in ops_provider.NATIVE_ENTRIES:
        assert "native." + entry in ops
    p = ops_provider.providers(op_name="native.glu")
    assert len(p) == 1
    assert p[0]["backend"] == "cuda" and p[0]["entry"] == "glu"
    assert p[0]["caps"] == {"native_kernels": True} and p[0]["lazy"] is True

    rep = ops_provider.report(backend="cuda", caps={"native_kernels": True}, arch=(7, 0))
    assert rep["active_backend"] == "cuda"
    assert rep["caps"] == {"native_kernels": True}
    assert rep["arch"] == (7, 0)
    assert rep["native"]["entries"] == list(ops_provider.NATIVE_ENTRIES)
    assert rep["counts"]["by_backend"].get("cuda", 0) >= len(ops_provider.NATIVE_ENTRIES)
    json.dumps(rep)                                 # 不抛 TypeError

    # 显式 instance：caps/arch 来自实例（不触碰真实 CUDA）
    r2 = ops_provider.report(backend="cuda", instance=_CudaLike())
    assert r2["instance"] == "cuda-like"
    assert r2["caps"]["native_kernels"] is True
    assert r2["arch"] == (7, 0)
    assert r2["counts"]["ops"] == len(set(rep["ops"]))
