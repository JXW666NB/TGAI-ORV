# -*- coding: utf-8 -*-
"""R249 — 扩展算子后端 provider 分派层（op/backend/dtype/caps → callable）。

## 定位

`backend.py` 的 79 个方法与 R243 的扩展能力表回答的是「后端声明自己会什么」；
`dispatch.py` 回答的是「按能力/架构/dtype 选实现」。本模块把两者接起来，
作为**扩展算子模块调用原生内核的唯一入口**（复用 dispatch 的登记表、缓存与
能力判定，不重复造轮子）：

```python
from tgai_go.train import ops_provider

fn = ops_provider.resolve("native.unary")      # 当前活动后端没有 provider → None
if fn is not None:
    out = fn("relu6", x)                       # 不可用/失败时仍返回 None，调用方走组合回退
```

## 约定

* provider 以 `(op, backend, dtype, caps, min_cc/max_cc, prio)` 登记在
  `dispatch` 的同一张表里（`plugin.op` 与 ops_provider 共用缓存与冲突规则）。
* `native.*`（23 个公开 `native_kernels` 入口）默认登记为 **cuda** 后端的
  provider，要求 `native_kernels` 能力；包装函数是**懒**的 —— 注册/解析阶段
  既不 import 也不编译 `native_kernels`，只有真正调用时才导入。
* 活动后端与 `TG_BACKEND` / `backend.get()` 同源（`backend.selected_name()`）：
  未显式传 `caps` 时，从当前实例的 `backend.capabilities(inst)` 取能力；
  `arch` 可由实例属性 / `device_caps()` 推导，也可显式传入。
* **不跨后端**：dispatch 只查 `(op, 当前后端)` 与 `(op, "*")`。`native.*` 只登记在
  `cuda` 上，所以 `TG_BACKEND=numpy_ref` 等活动后端绝不会静默命中 CUDA provider
  （回退返回 None；strict 抛 `ProviderError`）。
* 两种模式：默认 `strict=False` 返回 None（调用方走组合回退）；
  `strict=True` 抛 `ProviderError`，消息说明缺什么能力、为何后端不匹配、怎么修。
* 诊断：`list_ops()` / `providers()` / `report()`；`backend` 模块导出别名：
  `backend.list_ops` / `backend.providers` / `backend.provider_report`。
"""

from __future__ import annotations

import weakref

from . import dispatch

__all__ = [
    "ProviderError",
    "NATIVE_ENTRIES",
    "NATIVE_OP_PREFIX",
    "register_provider",
    "register",
    "resolve",
    "resolve_provider",
    "require_provider",
    "list_ops",
    "providers",
    "report",
    "provider_report",
    "clear",
]

#: native_kernels 的公开算子入口（与 ``native_kernels.__all__`` 中的函数一致）。
NATIVE_ENTRIES = (
    "unary",
    "pool1d",
    "pool2d",
    "pool3d",
    "adaptive_pool2d",
    "adaptive_pool3d",
    "extreme",
    "conv2d",
    "instance_norm",
    "pad",
    "unfold",
    "glu",
    "bicubic2d",
    "conv_transpose1d",
    "overlap_add",
    "fft_real",
    "ifft_packed",
    "spectrum_power",
    "mel_project",
    "stft_forward",
    "slice_axis_fwd",
    "slice_axis_bwd",
    "istft_core",
)

#: provider op 命名空间：``native.<entry>``。
NATIVE_OP_PREFIX = "native."

#: native provider 要求后端声明 ``native_kernels`` 能力（R243）。
NATIVE_CAPS = {"native_kernels": True}

_NATIVE_SENTINEL = NATIVE_OP_PREFIX + "unary"

#: id(fn) -> {"source", "entry", "lazy"}；用于诊断与 native 自愈判断。
_META_BY_FN = {}


class ProviderError(RuntimeError):
    """扩展算子 provider 不可用（strict 模式 / 无法满足能力或后端条件）。"""


# ═══════════════════════════════════════════════════════════════════════════
# 1. 内置 native_kernels provider（cuda，懒包装）
# ═══════════════════════════════════════════════════════════════════════════


def _make_native_provider(entry):
    """构造一个懒包装：调用时才 import native_kernels，返回原生入口的结果。"""

    def provider(*args, **kwargs):
        from . import native_kernels as _native
        return getattr(_native, entry)(*args, **kwargs)

    provider.__name__ = "native_%s_provider" % entry
    provider.__qualname__ = "ops_provider.native_%s_provider" % entry
    provider.__doc__ = ("cuda provider -> native_kernels.%s（懒导入；"
                        "非 CUDA/不可用/失败时返回 None 由调用方回退）" % entry)
    provider._ops_provider_entry = entry
    provider._ops_provider_lazy = True
    return provider


def _register_native_providers():
    for entry in NATIVE_ENTRIES:
        fn = _make_native_provider(entry)
        _META_BY_FN[id(fn)] = {"source": "native_kernels", "entry": entry, "lazy": True}
        dispatch.register_impl(
            NATIVE_OP_PREFIX + entry, "cuda", fn,
            caps=dict(NATIVE_CAPS), dtype=None, prio=0,
        )


def _native_provider_present():
    for reg in dispatch.implementations(_NATIVE_SENTINEL, "cuda"):
        if _META_BY_FN.get(id(reg["fn"]), {}).get("source") == "native_kernels":
            return True
    return False


def _ensure_native():
    """保证内置 native provider 在 dispatch 表中（dispatch.clear() 后自动补回）。"""
    if not _native_provider_present():
        _register_native_providers()


# ═══════════════════════════════════════════════════════════════════════════
# 2. 活动后端上下文（与 TG_BACKEND / backend.get 同源，不静默跨后端）
# ═══════════════════════════════════════════════════════════════════════════


def _selected_name(backend=None):
    from . import backend as _backend
    b = None if backend is None else str(backend).strip().lower()
    if not b:
        b = None
    return _backend.selected_name(b)


def _is_active_request(backend):
    """调用方是否在问“当前活动后端”（backend=None 或等于 selected_name）。"""
    b = None if backend is None else str(backend).strip().lower()
    if not b:
        return True
    return b == _selected_name(None)


def _active_instance():
    """取当前活动后端实例；取不到（如 CPU 机器上默认 cuda）返回 None。

    用 ``check=False``：``numpy_ref`` 这类模板后端缺 79 个接口中的一部分，
    仍应能作为活动后端报告自己的（空）能力表，而不是被 ``backend.get()``
    的完整性检查先拦掉。
    """
    from . import backend as _backend
    try:
        return _backend.get(check=False)
    except Exception:                       # noqa: BLE001
        return None


#: 按实例弱引用缓存能力表/架构（方法是否存在是实例的结构属性，不会热更新）。
_CAPS_CACHE = weakref.WeakKeyDictionary()
_ARCH_CACHE = weakref.WeakKeyDictionary()


def _cache_get(cache, inst):
    try:
        return cache.get(inst)
    except TypeError:                       # 不可哈希 / 不支持弱引用（如 __slots__ 对象）
        return None


def _cache_set(cache, inst, value):
    try:
        cache[inst] = value
    except TypeError:
        pass


def _caps_of(inst):
    """从实例探测扩展能力（与 backend.capabilities 同一来源；按实例弱引用缓存）。"""
    if inst is None:
        return {}
    hit = _cache_get(_CAPS_CACHE, inst)
    if hit is not None:
        return dict(hit)
    from . import backend as _backend
    try:
        caps = dict(_backend.capabilities(inst))
    except Exception:                       # noqa: BLE001
        caps = {}
    _cache_set(_CAPS_CACHE, inst, dict(caps))
    return caps


def _probe_arch(inst):
    """尽力从实例推导计算能力 arch（不落缓存）；推导不到返回 None（不猜）。"""
    for attr in ("arch", "cc", "compute_capability"):
        v = getattr(inst, attr, None)
        if v is not None:
            return v
    ready = getattr(inst, "ready", None)
    probe = getattr(inst, "device_caps", None)
    if callable(probe) and (ready is None or ready):
        try:
            caps = probe()
            if isinstance(caps, dict):
                for key in ("cc", "arch", "compute_capability"):
                    if caps.get(key) is not None:
                        return caps[key]
        except Exception:                   # noqa: BLE001
            pass
    return None


def _arch_of(inst):
    """从实例推导 arch（按实例弱引用缓存；缓存 None 也记录，避免重复探测）。"""
    if inst is None:
        return None
    hit = _cache_get(_ARCH_CACHE, inst)
    if hit is not None:
        return hit[0]
    arch = _probe_arch(inst)
    _cache_set(_ARCH_CACHE, inst, (arch,))
    return arch


# ═══════════════════════════════════════════════════════════════════════════
# 3. 注册 / 解析
# ═══════════════════════════════════════════════════════════════════════════


def register_provider(op_name, backend, fn, *, caps=None, min_cc=None, max_cc=None,
                      dtype=None, prio=0):
    """为 ``(op_name, backend)`` 登记一个 provider（复用 dispatch.register_impl）。

    参数
    ----
    op_name : str
        算子名（本层约定用命名空间，如 ``native.glu``、``myop.fused``）。
    backend : str
        后端名；``"*"`` 表示任何后端的通用实现。名字统一转小写。
    fn : callable
        provider 本体；调用约定由 op 定义（``native.*`` 与 native_kernels 同签名）。
    caps : dict | None
        要求后端具备的能力（值可为 bool 或 ``(min, max)`` 区间），全部满足才候选。
    min_cc / max_cc : tuple|str|int|None
        计算能力范围；未给 arch 时不满足带 cc 约束的实现。
    dtype : str | None
        限定 dtype；None = 通用。
    prio : int
        同条件候选优先级（大者优先；同优先级按登记顺序）。
    """
    op = str(op_name).strip()
    if not op:
        raise ValueError("provider 的 op_name 不能为空。修法：传如 \"native.unary\" / \"myop.fused\"")
    be = str(backend).strip().lower()
    if not be:
        raise ValueError("provider 的 backend 不能为空。修法：传 \"cuda\" / \"*\" / 具体后端名")
    dispatch.register_impl(op, be, fn, caps=caps, min_cc=min_cc, max_cc=max_cc,
                           dtype=dtype, prio=prio)
    _META_BY_FN[id(fn)] = {"source": "ops_provider", "entry": None, "lazy": False}
    return fn


#: ``register_provider`` 的短别名（``ops_provider.register(...)``）。
register = register_provider


def _fmt_cc(cc):
    if cc is None or cc[0] is None:
        return None
    return "%d.%d" % (int(cc[0]), int(cc[1] or 0))


def _failure_reason(op_name, bname, caps, arch, dtype):
    regs = dispatch.registrations(op_name=op_name)
    if not regs:
        return "op %r 没有任何后端登记 provider" % (op_name,)
    same = [r for r in regs if r["backend"] == bname]
    wildcard = [r for r in regs if r["backend"] == "*"]
    if not same and not wildcard:
        others = sorted({r["backend"] for r in regs})
        return ("该 op 只登记在后端 %s 上，当前后端 %r 不会跨后端复用"
                % ("/".join(repr(x) for x in others), bname))
    reasons = []
    for r in same + wildcard:
        bad = []
        for k, want in r["caps"].items():
            if k not in caps:
                bad.append("缺能力 %s（要求 %r，当前 caps 无此项）" % (k, want))
            elif not dispatch._caps_ok({k: want}, {k: caps[k]}):
                bad.append("能力 %s 不满足（要求 %r，当前 %r）" % (k, want, caps[k]))
        if not dispatch._cc_ok(dispatch._arch_tuple(arch), r["min_cc"], r["max_cc"]):
            bad.append("计算能力不满足 %s..%s（当前 arch=%r）"
                       % (_fmt_cc(r["min_cc"]), _fmt_cc(r["max_cc"]), arch))
        if r["dtype"] is not None and dtype is not None and r["dtype"] != str(dtype):
            bad.append("只支持 dtype=%s（当前 %r）" % (r["dtype"], dtype))
        if bad:
            reasons.append("；".join(bad))
    if not reasons:
        reasons.append("候选条件不满足（caps=%r arch=%r dtype=%r）" % (caps, arch, dtype))
    return "；".join(sorted(set(reasons)))


def _error_message(op_name, bname, caps, arch, dtype):
    reason = _failure_reason(op_name, bname, caps, arch, dtype)
    return (
        "扩展算子 provider 不可用：op=%r backend=%r dtype=%r arch=%r caps=%r。\n"
        "原因：%s。\n"
        "说明：provider 只按 (op, 后端) 分派，非 CUDA 活动后端不会静默复用 CUDA provider。\n"
        "修法：1) 用回退模式 resolve(...)（返回 None）走调用方组合实现；"
        "2) 用 register_provider(op_name, backend, fn, caps=...) 为该后端登记实现；"
        "3) 确认后端能力（backend.capabilities(inst)）以及 dtype/arch 条件。"
        % (op_name, bname, dtype, arch, caps, reason)
    )


def resolve(op_name, backend=None, *, caps=None, arch=None, dtype=None,
            strict=False, instance=None):
    """解析 provider（单次分派 + dispatch 缓存）。

    参数
    ----
    op_name : str
        算子名，如 ``"native.unary"``。
    backend : str | None
        后端名；None = 当前活动后端（``TG_BACKEND`` > 已激活 > ``"cuda"``）。
        显式指定的后端与活动后端不同时，不会去构造/切换活动实例；此时若未传
        ``caps``/``instance``，能力按空表处理（保守：不假设它具备任何能力）。
    caps : dict | None
        后端能力表；None 时从当前活动实例的 ``backend.capabilities(inst)`` 取。
    arch : tuple|str|int|None
        计算能力；None 时尝试从实例属性/``device_caps()`` 推导。
    dtype : str | None
        请求数据类型。
    strict : bool
        False（默认）= 无可用 provider 返回 None；True = 抛 ``ProviderError``。
    instance : object | None
        可选的显式后端实例（用于测试 fake 后端或已持有实例的调用方）；
        在 ``caps``/``arch`` 未显式给出时作为能力/架构来源。

    返回
    ----
    callable | None
        命中时返回 provider 本体；回退模式无命中返回 None。
    """
    _ensure_native()
    bname = _selected_name(backend)
    inst = instance
    if inst is None and caps is None and _is_active_request(backend):
        inst = _active_instance()
    ctx_caps = dict(caps) if caps is not None else _caps_of(inst)
    ctx_arch = arch
    if ctx_arch is None and inst is not None:
        ctx_arch = _arch_of(inst)
    try:
        return dispatch.resolve(op_name, bname, caps=ctx_caps, arch=ctx_arch, dtype=dtype)
    except dispatch.DispatchError as ex:
        if strict:
            msg = _error_message(op_name, bname, ctx_caps, ctx_arch, dtype)
            raise ProviderError(msg) from ex
        return None


#: 别名（语义更显式；``backend.resolve_provider`` 导出的就是它）。
resolve_provider = resolve


def require_provider(op_name, backend=None, *, caps=None, arch=None, dtype=None,
                     instance=None):
    """严格模式：无可用 provider 时抛 ``ProviderError``（等价 resolve(..., strict=True)）。"""
    return resolve(op_name, backend, caps=caps, arch=arch, dtype=dtype,
                   strict=True, instance=instance)


# ═══════════════════════════════════════════════════════════════════════════
# 4. 诊断
# ═══════════════════════════════════════════════════════════════════════════


def list_ops(backend=None):
    """已登记 provider 的 op 名（排序；backend 非 None 时只看该后端）。"""
    _ensure_native()
    be = None if backend is None else (str(backend).strip().lower() or None)
    regs = dispatch.registrations(backend=be)
    return sorted({r["op"] for r in regs})


def providers(op_name=None, backend=None):
    """已登记 provider 的结构化列表（按 op/backend 排序；可 JSON 序列化）。"""
    _ensure_native()
    be = None if backend is None else (str(backend).strip().lower() or None)
    out = []
    for r in dispatch.registrations(op_name=op_name, backend=be):
        meta = _META_BY_FN.get(id(r["fn"]), {})
        out.append({
            "op": r["op"],
            "backend": r["backend"],
            "caps": dict(r["caps"]),
            "dtype": r["dtype"],
            "min_cc": _fmt_cc(r["min_cc"]),
            "max_cc": _fmt_cc(r["max_cc"]),
            "prio": r["prio"],
            "source": meta.get("source", "dispatch"),
            "lazy": bool(meta.get("lazy", False)),
            "entry": meta.get("entry"),
            "fn": getattr(r["fn"], "__name__", type(r["fn"]).__name__),
        })
    return out


def report(backend=None, *, caps=None, arch=None, instance=None):
    """provider 诊断报告：活动后端、能力、已登记 provider 与统计（可 JSON 序列化）。"""
    _ensure_native()
    bname = _selected_name(backend)
    inst = instance
    if inst is None and caps is None and _is_active_request(backend):
        inst = _active_instance()
    ctx_caps = dict(caps) if caps is not None else _caps_of(inst)
    ctx_arch = arch if arch is not None else (_arch_of(inst) if inst is not None else None)
    provs = providers()
    all_ops = sorted({p["op"] for p in provs})
    by_backend = {}
    for p in provs:
        by_backend[p["backend"]] = by_backend.get(p["backend"], 0) + 1
    return {
        "active_backend": bname,
        "instance": None if inst is None else getattr(inst, "name", type(inst).__name__),
        "caps": ctx_caps,
        "arch": ctx_arch,
        "ops": all_ops,
        "providers": provs,
        "counts": {"ops": len(all_ops), "providers": len(provs),
                   "by_backend": dict(sorted(by_backend.items()))},
        "native": {
            "entries": list(NATIVE_ENTRIES),
            "ops": [NATIVE_OP_PREFIX + e for e in NATIVE_ENTRIES],
            "lazy": True,
            "caps": dict(NATIVE_CAPS),
            "backend": "cuda",
        },
    }


#: 显式别名：``backend.provider_report`` 导出的就是它。
provider_report = report


def clear():
    """清空 dispatch 登记/缓存并补回内置 native provider（测试用）。"""
    dispatch.clear()
    _ensure_native()


# 导入即登记内置 native provider（只登记懒包装，不 import/编译 native_kernels）。
_ensure_native()
