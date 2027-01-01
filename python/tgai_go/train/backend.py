# -*- coding: utf-8 -*-
"""训练后端：接口契约、登记表与探测（P0 后端抽象，唯一权威入口）。

本文件是「后端」这件事的唯一定义处，分三段（不设第二入口 / 过渡层）：

1. **契约**：`GROUPS`（按组列出的方法名）、能力位 `EXTENSION_CAPABILITIES` /
   `CAPABILITY_PROBES`、`report()` / `missing()` / `capabilities()`；
2. **登记表与实例发现**：内置工厂表 `BUILTIN_BACKENDS`、登记表 `_REGISTRY`、
   实例缓存、活动后端、`register / available / selected_name / get / resolve / reset`；
3. **探测**：`probe()` 按 `PREFERRED` 顺序试构造 + 体检，不抛异常、不改活动后端。

## 为什么要这一层

`tgai_go.train.__init__` 里有几百处 `rt.xxx(...)`，直接绑死在 `cuda.py` 的具体类上。
要接 Vulkan / ROCm，不可能把每个调用点都改一遍。

这一层提供**唯一的取后端入口**：

```python
from tgai_go.train import backend
rt = backend.get()                        # 默认按 TG_BACKEND / 自动选择
backend.register("rocm", make_rocm)       # 新后端从这里登记
backend.probe(["rocm", "numpy_ref"])      # 探测：不抛异常、不改活动后端
print(backend.report(rt))                 # 体检：缺哪些方法 / 能力表
```

`tgai_go.train._cuda()` 也走这里，所以**现有 79 个调用点一个都不用改**。

## 接口到底有多少？

不是 179 个。实测（从 `__init__.py` 里 `rt.xxx(` 的全部调用点提取）训练路径只用到 **79 个**，
其中 17 个是 MoE 专用（可选）。分组见 `GROUPS`；`core_methods()` 是 dense 模型训练的
最小必做集合（54 个），`fallback_methods()`（8 个）是融合核、可回退。

## 新增内置后端

在 `BUILTIN_BACKENDS` 加一行「名字 → 工厂」。工厂**懒构造**，自己抛出的异常就是
「该后端在当前环境不可用」的真相（`get()` / `probe()` 都原样利用它）。
设备后端（ROCm / MUSA / 昇腾 / 寒武纪 / 沐曦）的真实驱动初始化、内核编译与可用性
一律属于 [NEEDS_HARDWARE_CHECK]：没有真机验证前，代码与文档都不得声称可用。

## 语义契约（每条都必须一致，否则数值对不上）

* 所有缓冲区是**连续行优先**的 float32（除非显式声明 dtype）；
* `sync()` 前所有操作**异步**，`sync()` 之后主机可见；
* `h2d/d2h` 是同步拷贝；
* `*_strided_batched` 的 batch 维在**最外层**（stride = 内层元素数）；
* `gemm_nt(A,B)` 算 `A[M,K] @ B[N,K]^T`；`gemm_tn(A,B)` 算 `A[K,M]^T @ B[K,N]`；
* 反向算子的入参梯度布局与前向输出一致。
"""
from __future__ import annotations

import importlib
import os
import sys

# ---- 1. 契约：接口清单 / 能力位 / 体检 --------------------------------------

GROUPS = {
    "内存/拷贝": [
        "empty", "zeros", "full", "clone", "h2d", "d2h", "sync",
    ],
    "形状/布局": [
        "reshape", "permute", "swap_last2", "transpose2d", "broadcast_to",
    ],
    "归约": [
        "sum_all", "sum_axis", "sumsq_sequential", "read_scalar",
    ],
    "GEMM": [
        "sgemm", "gemm_nt", "gemm_tn", "bmm", "sgemm_mode",
        "sgemm_strided_batched", "sgemm_nt_strided_batched", "sgemm_tn_strided_batched",
        "matmul_general",
    ],
    "逐元素": [
        "add", "add_", "mul", "scale", "scale_inplace", "exp",
        "div_scalar", "pow_scalar", "sub_scale_", "unbroadcast",
    ],
    "归一化": [
        "rmsnorm_fwd", "rmsnorm_bwd",
    ],
    "注意力": [
        "softmax_lastdim", "softmax_lastdim_bwd",
        "log_softmax_lastdim", "log_softmax_lastdim_bwd",
        "attn_nop_fwd_stats", "attn_nop_bwd_flash", "ensure_attn_nop",
    ],
    "融合核（可回退）": [
        "silu_mul_fwd", "silu_mul_bwd", "silu_fwd_inplace", "silu_bwd_da",
        "fused_rope_", "fused_rope_bwd",
        "attn_mask_softmax_", "attn_mask_softmax_bwd",
    ],
    "嵌入/损失": [
        "emb_fwd", "emb_bwd", "ce_fwd", "ce_bwd",
        "index_gather", "index_scatter_add",
    ],
    "优化器": [
        "adamw", "muon_momentum",
    ],
    "MoE（可选）": [
        "moe_topk", "moe_sigmoid", "moe_compact", "moe_gather_pairs",
        "moe_gather_rows", "moe_gather_slots", "moe_scatter_pairs",
        "moe_scatter_rows", "moe_scatter_rows_add", "moe_scatter_slots",
        "moe_row_dot", "moe_row_scale",
        "grouped_nn", "grouped_nt", "grouped_tn",
        "cat_extract", "cat_place",
    ],
    "内部/调试": [
        "_fn", "_numpy_exact_gemm",
    ],
}

OPTIONAL_GROUPS = ("MoE（可选）",)

#: 「融合核」这组是**可回退**的：新后端可以先不实现，由 Python 组合的等价路径顶上。
#: 这样接 Vulkan/ROCm 的门槛从 79 个方法降到「核心组」那些。
FALLBACK_GROUPS = ("融合核（可回退）",)

#: 核心组 = 剩下所有组。**新后端只要实现这些就能训 dense 模型。**
CORE_GROUPS = tuple(g for g in GROUPS
                    if g not in OPTIONAL_GROUPS and g not in FALLBACK_GROUPS)

# ---- 扩展能力（P0 后端抽象补课，R243） -------------------------------------
#
# 上面的 79 个方法只覆盖旧 dense/MoE 主干。R226 起新增的算子/原生内核
# （elementwise、pool、conv、fft/stft、多模态/音频/视觉辅助算子）**不在**
# 这 79 个方法里：它们之前直接调用 `_cuda()` 并假设拿到的一定是 CudaRuntime。
# 这里有两点必须说清：
#   1. 能力是**显式声明**的；未声明的后端调用扩展算子时必须明确报「不支持/回退」，
#      不能静默把 `_cuda()` 当成 CUDA 运行时用（TG_BACKEND=numpy_ref 时它是
#      NumpyBackend，并没有 native 内核方法）。
#   2. 这层只是**能力契约与探测**，不等于 R226–R242 的每个算子都已经改成
#      按后端分派；目前只有 native_kernels 接入了能力闸门，其余算子仍待逐个迁移。
EXTENSION_CAPABILITIES = {
    "fp16_gemm": "fp16 输入 + fp32 累加的 GEMM 路径（_fp16_state/_sgemm_f16）",
    "native_kernels": "R233+ 原生 NVRTC 内核协议（_load_optional_module/launch/empty）",
    "native_attention": "融合 attention 原生路径（ensure_attn_nop）",
    "moe_ops": "MoE 路由/分组 GEMM（moe_topk/grouped_nn/grouped_nt/grouped_tn）",
}

#: 能力 -> 实例上必须具备的可调用方法。全部具备才算支持。
CAPABILITY_PROBES = {
    "fp16_gemm": ("_fp16_state", "_sgemm_f16"),
    "native_kernels": ("_load_optional_module", "launch", "empty"),
    "native_attention": ("ensure_attn_nop",),
    "moe_ops": ("moe_topk", "grouped_nn", "grouped_nt", "grouped_tn"),
}


def capabilities(inst):
    """返回实例的扩展能力表 {能力名: bool}；只做属性探测，不初始化设备/不编译内核。

    若实例提供 ``CAPABILITIES`` 字典（如参考后端的 ``{"native_attention": False}``），
    其中的 ``False`` 可把属性探测到的能力**收紧**为 False —— 仅用于「方法存在但只是参考/
    无操作实现，不是设备融合核」的诚实声明；不能把属性探测不到的能力谎报为 True。
    """
    declared = getattr(inst, "CAPABILITIES", None) or {}
    out = {}
    for name, attrs in CAPABILITY_PROBES.items():
        ok = all(callable(getattr(inst, a, None)) for a in attrs)
        if ok and isinstance(declared, dict) and declared.get(name) is False:
            ok = False
        out[name] = ok
    return out


def supports(inst, capability):
    """实例是否声明支持某项扩展能力；未知能力名返回 False（不猜）。"""
    name = str(capability)
    if name not in CAPABILITY_PROBES:
        return False
    return bool(capabilities(inst).get(name, False))


def require_capability(inst, capability, what=None):
    """扩展算子入口的能力闸门：不支持就抛清晰错误，不静默走 CUDA/CPU。

    `what` 是调用方算子名（例如 "native_kernels.unary"），只用于错误信息。
    """
    name = str(capability)
    if supports(inst, name):
        return True
    bname = getattr(inst, "name", type(inst).__name__)
    desc = EXTENSION_CAPABILITIES.get(name, "未知扩展能力")
    raise RuntimeError(
        "后端 %r 不支持扩展能力 %r（%s）%s。\n"
        "修法：该算子属于 R226+ 扩展层，当前只在声明了该能力的后端上可用；"
        "请换用 CUDA 后端，或为新后端实现对应方法（见 backend.EXTENSION_CAPABILITIES "
        "与 docs/BACKEND_PORTING.md 的扩展能力一节）。"
        % (bname, name, desc, ("；调用点: %s" % what) if what else ""))


def core_methods():
    """新后端的最小必做集合（dense 模型训练）。"""
    out = []
    for g in CORE_GROUPS:
        out.extend(GROUPS[g])
    return out


def fallback_methods():
    """可回退组：缺了也能跑（走组合路径），但会慢一些。"""
    out = []
    for g in FALLBACK_GROUPS:
        out.extend(GROUPS[g])
    return out


def report(inst):
    """给一个后端实例出分层体检报告（接入新后端先跑这个）。"""
    core = core_methods()
    fb = fallback_methods()
    opt = []
    for g in OPTIONAL_GROUPS:
        opt.extend(GROUPS[g])
    miss_core = [m for m in core if not callable(getattr(inst, m, None))]
    miss_fb = [m for m in fb if not callable(getattr(inst, m, None))]
    miss_opt = [m for m in opt if not callable(getattr(inst, m, None))]
    return {
        "name": getattr(inst, "name", type(inst).__name__),
        "core": (len(core) - len(miss_core), len(core)),
        "fallback": (len(fb) - len(miss_fb), len(fb)),
        "optional": (len(opt) - len(miss_opt), len(opt)),
        "missing_core": miss_core,
        "missing_fallback": miss_fb,
        "missing_optional": miss_opt,
        "trainable_dense": not miss_core,
        "capabilities": capabilities(inst),
    }


def required_methods(include_optional: bool = True):
    """返回接口方法名列表。"""
    out = []
    for name, items in GROUPS.items():
        if not include_optional and name in OPTIONAL_GROUPS:
            continue
        out.extend(items)
    return out


def missing(inst, include_optional: bool = False):
    """检查一个后端实例缺哪些方法（新后端接入时先跑这个）。"""
    return [m for m in required_methods(include_optional) if not callable(getattr(inst, m, None))]


# ---- 2. 登记表与实例发现 ----------------------------------------------------
#
# 状态就这三份，都在本模块：_REGISTRY（登记表）/ _CACHE（实例缓存）/ _ACTIVE（活动后端）。

_REGISTRY = {}          # name -> factory() -> 实例
_CACHE = {}             # name -> 实例
_ACTIVE = None          # 当前实例
_ACTIVE_NAME = None
_TOKEN = 0              # register/reset 自增，供热路径做廉价失效判断

#: 推荐实现顺序（覆盖面优先）。`probe()` 默认按此顺序。
PREFERRED = ("cuda", "rocm", "vulkan", "numpy_ref", "cpu")


def _cuda_factory():
    """NVIDIA 后端：懒导入 `tgai_go.train.cuda`（避开包属性名冲突）。"""
    pkg = sys.modules["tgai_go.train"]
    saved = pkg.__dict__.get("cuda")
    mod = importlib.import_module("tgai_go.train.cuda")
    if saved is not None and saved is not mod:
        pkg.__dict__["cuda"] = saved
    return mod.runtime()


def _numpy_ref_factory():
    """参考后端（CPU / NumPy）。无设备依赖，也是新后端的对照模板。"""
    return importlib.import_module("tgai_go.train.backends.numpy_ref").make()


#: 内置后端名 → 工厂。新增内置后端改这张表；外部接入用 register(name, factory)。
BUILTIN_BACKENDS = {
    "cuda": _cuda_factory,
    "numpy_ref": _numpy_ref_factory,
}


def cache_token():
    """热路径用的失效令牌：变了就说明缓存的实例该重建。"""
    return _TOKEN


def register(name, factory, replace=False):
    """登记一个后端工厂。factory 必须无参并返回实例（或抛异常表示不可用）。"""
    name = str(name).strip().lower()
    if not name:
        raise ValueError("后端名不能为空" + "。修法：传非空字符串，例如「cuda」/「vulkan」")
    if name in _REGISTRY and not replace:
        raise ValueError("后端 %r 已登记；要替换请传 replace=True" % name + "。修法：换一个名字，或显式传 replace=True")
    global _TOKEN
    _REGISTRY[name] = factory
    _TOKEN += 1


def available():
    """已登记的后端名（不代表当前环境真能用）。"""
    return sorted(_REGISTRY)


def selected_name(name=None):
    """返回 ``get()`` 将要使用的后端名（不构造实例）。

    语义：``TG_BACKEND`` > 当前已激活后端 > ``"cuda"``。
    """
    if name:
        return str(name).strip().lower()
    env = os.environ.get("TG_BACKEND", "").strip().lower()
    if env:
        return env
    return _ACTIVE_NAME or "cuda"


def active_name():
    return _ACTIVE_NAME


def factory_for(name):
    """登记表或内置表里的工厂；都没有返回 None。"""
    nm = str(name).strip().lower()
    return _REGISTRY.get(nm) or BUILTIN_BACKENDS.get(nm)


def instantiate(name):
    """取实例（缓存优先，否则用工厂构造并缓存）。**不改变活动后端**。

    未登记且不在内置表 → KeyError；工厂抛的异常原样抛出（就是「不可用」的真相）。
    """
    nm = str(name).strip().lower()
    inst = _CACHE.get(nm)
    if inst is not None:
        return inst
    fac = factory_for(nm)
    if fac is None:
        raise KeyError(nm)
    inst = fac()
    _CACHE[nm] = inst
    return inst


def resolve(name):
    """取实例并设为活动后端；内置后端在未登记时于此处懒注册。"""
    global _ACTIVE, _ACTIVE_NAME
    want = str(name).strip().lower()
    if want not in _REGISTRY:
        fac = BUILTIN_BACKENDS.get(want)
        if fac is None:
            raise NotImplementedError(
                "后端 %r 尚未登记。已登记：%s。\n"
                "修法："
                "要接新后端：tgai_go.train.backend.register(%r, factory)，"
                "接口清单见 backend.required_methods()。" % (
                    want, ", ".join(available()) or "(空)", want))
        register(want, fac)
    inst = instantiate(want)
    _ACTIVE, _ACTIVE_NAME = inst, want
    return inst


def get(name=None, *, check=True):
    """取后端实例（带缓存）。name 为空时按 TG_BACKEND → 当前 → cuda。"""
    want = selected_name(name)
    inst = resolve(want)
    if check:
        lack = missing(inst)
        if lack:
            raise RuntimeError(
                "后端 %r 缺少 %d 个接口方法：%s\n"
                "修法：补上这些方法，或把可选组标进 GROUPS（MoE 相关可选，详见 tgai_go.train.backend.GROUPS）"
                % (want, len(lack), ", ".join(lack[:10]) + ("..." if len(lack) > 10 else "")))
    return inst


def reset(name=None):
    """清缓存（测试用；也用于切换后端后强制重建实例）。"""
    global _ACTIVE, _ACTIVE_NAME, _TOKEN
    _CACHE.clear()
    _ACTIVE, _ACTIVE_NAME = None, (str(name).strip().lower() if name else None)
    _TOKEN += 1


# ---- 3. 探测 ----------------------------------------------------------------


def probe(names=None):
    """按 ``PREFERRED`` 顺序探测后端；返回 ``[{"name","ok","trainable_dense","missing_core","error"}]``。

    * 不抛异常：工厂抛出的异常就是「后端不可用」的真相，进该项的 ``error``；
    * 不改变活动后端：只构造/缓存实例，不写 ``_ACTIVE``；
    * 只做构造 + ``report()`` 体检，不调用任何算子 —— 数值与性能须在目标设备另验，
      设备相关路径一律 ``[NEEDS_HARDWARE_CHECK]``。
    """
    order = list(PREFERRED) if names is None else [str(n).strip().lower() for n in names]
    out = []
    for nm in order:
        if factory_for(nm) is None:
            out.append({"name": nm, "ok": False, "trainable_dense": False,
                        "missing_core": [], "error": "后端未登记（不在 _REGISTRY 也不在内置后端表）"})
            continue
        try:
            rep = report(instantiate(nm))
            out.append({"name": nm, "ok": True, "trainable_dense": bool(rep["trainable_dense"]),
                        "missing_core": list(rep["missing_core"]), "error": None})
        except Exception as exc:      # noqa: BLE001 —— 探测把不可用原因收进结果
            out.append({"name": nm, "ok": False, "trainable_dense": False,
                        "missing_core": [], "error": "%s: %s" % (type(exc).__name__, exc)})
    return out


for _name, _factory in BUILTIN_BACKENDS.items():
    register(_name, _factory)

# ---- 扩展算子 provider 分派层（R249）-------------------------------------
#
# `ops_provider` 复用 `dispatch` 的登记表/缓存，把 R226+ 扩展算子对原生内核的
# 直接依赖改成 (op, backend, dtype, caps) 分派。这里只做导出/别名，导入本模块
# **不会** eager 导入或编译 `native_kernels`（23 个 provider 都是懒包装）。
from . import ops_provider as ops_provider                    # noqa: E402
from .ops_provider import (                                  # noqa: E402
    ProviderError,
    register_provider,
    resolve_provider,
    require_provider,
    list_ops,
    providers,
    provider_report,
)
