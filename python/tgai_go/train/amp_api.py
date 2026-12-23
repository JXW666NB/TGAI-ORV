# -*- coding: utf-8 -*-
"""可编程 AMP（0.9.20）：`T.amp()` 上下文、`amp_on/amp_off`、`GradScaler`。

## 与 PyTorch `torch.autocast` 的差别（必须说清）

PyTorch 的 autocast 是**逐算子策略**：它把一部分算子（matmul/conv）转 fp16、其它保持 fp32，
激活与梯度因此也可能是 fp16，所以**必须配 GradScaler** 防止梯度下溢。

ORV 的 AMP 走的是**更保守的一条路**：

| 项 | ORV | PyTorch autocast |
| --- | --- | --- |
| 参数（master weights） | **fp32 始终** | fp32（靠 autocast 临时转） |
| 激活/中间量 | **fp32** | fp16（autocast 区域内） |
| GEMM 输入 | fp16（每次调用前 cast） | fp16 |
| GEMM 累加 | **fp32**（`CUBLAS_COMPUTE_32F`） | fp32 |
| 梯度 | **fp32** | fp32（但由 fp16 激活反传，可能下溢） |
| 是否需要 loss scaling | **不需要**（梯度全程 fp32） | 需要 |

所以 `GradScaler` 在这里**不是必需品**；提供它是为了让 PyT 迁移代码不用改，且万一有人把激活也
cast 成 fp16 时可以兜住。默认 `amp()` 不开 scaler。

## 用法

```python
with T.amp():                 # 打开 fp16 GEMM + 权重影子缓存
    loss = model(x)
loss.backward()               # 梯度仍是 fp32，不需要 unscale
opt.step()
```

权重影子缓存会在 `opt.step()` 里自动失效（`Fp16MomAdamW` 已接），自定义优化器请自行
`T.amp_invalidate()`。
"""
import numpy as np

from . import _as_tensor

__all__ = ["amp", "amp_on", "amp_off", "amp_state", "amp_invalidate", "GradScaler",
           "clip_grad_norm_amp", "autocast_policy", "autocast_dtype_for",
           "AUTOCAST_LOW_PRECISION_OPS", "AUTOCAST_FP32_OPS"]

# ---------------------------------------------------------------------------
# PyTorch-style autocast per-op dtype policy (M3 / R86, contract layer)
# ---------------------------------------------------------------------------
AUTOCAST_LOW_PRECISION_OPS = frozenset({
    "matmul", "mm", "bmm", "addmm", "matvec", "linear", "gemm",
    "conv1d", "conv2d", "conv3d", "conv_transpose2d",
})
AUTOCAST_FP32_OPS = frozenset({
    "softmax", "log_softmax", "layer_norm", "group_norm", "rms_norm",
    "cross_entropy", "logsumexp", "sum", "mean", "norm", "var", "std",
    "exp", "log", "sqrt", "pow", "sigmoid", "tanh", "softplus", "gelu", "silu",
})
_AUTOCAST_STACK = []


def _norm_autocast_dtype(dtype):
    d = "fp32" if dtype is None else str(dtype).lower()
    if d in ("float16", "half", "fp16", "f16"):
        return "fp16"
    if d in ("bfloat16", "bf16", "b16"):
        return "bf16"
    if d in ("float32", "fp32", "f32", "float", "none"):
        return "fp32"
    raise ValueError("autocast dtype 只支持 fp16/bf16/fp32，收到 %r" % (dtype,))


class autocast_policy(object):
    """Minimal PyTorch `torch.autocast`-style dtype policy scope (contract layer).

    Records the requested autocast dtype for a block of code and answer
    ``autocast_dtype_for(op)`` for registered ops: low-precision ops
    (matmul/mm/bmm/addmm/linear/gemm/conv*) resolve to the autocast dtype;
    fp32 ops (softmax/layer_norm/group_norm/cross_entropy/reductions/exp/log...)
    stay fp32; everything else resolves to fp32 (promote-to-widest per PyT).
    This is a **policy/query helper**; ORV kernel dispatch does not yet read
    it automatically (amp GEMM-cast + amp_mlp MLP_FP16 remain the active paths).
    """

    def __init__(self, enabled=True, dtype="fp16"):
        self.enabled = bool(enabled)
        self.dtype = _norm_autocast_dtype(dtype)

    def __enter__(self):
        _AUTOCAST_STACK.append(self.dtype if self.enabled else "fp32")
        return self

    def __exit__(self, exc_type, exc, tb):
        if _AUTOCAST_STACK:
            _AUTOCAST_STACK.pop()
        return False


def autocast_dtype_for(op, dtype=None):
    """Return the compute dtype name ('fp16'/'bf16'/'fp32') for op under autocast.

    If dtype is None, use the innermost `autocast_policy` scope (or fp32 outside).
    """
    cur = _AUTOCAST_STACK[-1] if _AUTOCAST_STACK else "fp32"
    dt = _norm_autocast_dtype(dtype) if dtype is not None else cur
    if dt == "fp32":
        return "fp32"
    name = str(op).lower()
    if name in AUTOCAST_LOW_PRECISION_OPS:
        return dt
    if name in AUTOCAST_FP32_OPS:
        return "fp32"
    return "fp32"


def _rt():
    from . import _cuda
    return _cuda()


def _auto_compute_dtype():
    """按显卡能力挑**计算**精度：有 bf16 张量核 → bf16；只有 fp16 → fp16；都没有 → fp32。

    存储精度不走这里 —— 见 `T.precision_policy()['storage']`（默认 bf16，任何卡都行）。
    """
    try:
        import tgai_go.train as T
        return T.precision_policy()["compute"]
    except Exception:
        return "fp16"


def _set(on, dtype="auto", weight_cache=True):
    """底层开关：按 dtype 设置 fp16 / bf16 / tf32 的 GEMM 路径。"""
    rt = _rt()
    if not on:
        # 关 AMP 时三条路径都关。否则在 bf16 机器上 amp_off() 只关掉 fp16，
        # bf16 仍在开（默认 dtype 从 'fp16' 改成 'auto' 后这会更常见）。
        f16 = rt._fp16_state() if hasattr(rt, "_fp16_state") else {"on": False}
        f16["on"] = False
        if hasattr(rt, "_bf16_state"):
            rt._bf16_state()["on"] = False
        if hasattr(rt, "f16_cache_enable"):
            rt.f16_cache_enable(False)
        if hasattr(rt, "tf32_enable"):
            rt.tf32_enable(False)
        return f16
    kind = str(dtype).lower()
    if kind in ("", "auto", "none", "bfloat16"):
        # 'auto' 或 bf16 别名都按策略解析；bf16 在没有 bf16 算力的卡上会被降成 fp16
        kind = _auto_compute_dtype() if kind in ("", "auto", "none") else "bf16"
    if kind == "tf32":
        # 只用 cuBLAS 的 TF32 math mode：**不做任何 cast**（0 次发射、0 字节转换），
        # 但拿到的仍是 tensor core。为什么需要这条：`gemm` 模式在主机受限的配置里
        # 被 985 次 cast 发射（11.6 ms/步）拖成负优化，TF32 没有这个成本。
        # 实测 5090/seq512：off 0.1389 → tf32 0.1359（−2.2%），峰值显存不变。
        f16 = rt._fp16_state() if hasattr(rt, "_fp16_state") else {"on": False}
        f16["on"] = False
        if hasattr(rt, "_bf16_state"):
            rt._bf16_state()["on"] = False
        if hasattr(rt, "f16_cache_enable"):
            rt.f16_cache_enable(False)
        if not hasattr(rt, "tf32_enable"):
            raise RuntimeError("该后端没有 TF32 math mode（只有 CUDA 后端有）" +
                               "。修法：用 dtype='fp16'")
        if not rt.tf32_enable(True):
            raise RuntimeError(
                "本机 cuBLAS 不支持 TF32 math mode（sm_70 及更老的卡没有 TF32）" +
                "。修法：改用 dtype='fp16'，或 --amp off")
        return {"on": True, "tf32": True}
    if kind == "fp32":
        # 策略说没有可用的低精度算力：不启用 AMP，保持全 fp32（不是错误）
        f16 = rt._fp16_state() if hasattr(rt, "_fp16_state") else {"on": False}
        f16["on"] = False
        if hasattr(rt, "_bf16_state"):
            rt._bf16_state()["on"] = False
        if hasattr(rt, "f16_cache_enable"):
            rt.f16_cache_enable(False)
        if hasattr(rt, "tf32_enable"):
            rt.tf32_enable(False)
        return f16
    if kind in ("bf16", "bfloat16"):
        if not hasattr(rt, "_bf16_state"):
            raise RuntimeError("该后端没有 bf16 GEMM 支持" + "。修法：用 dtype='fp16'")
        st = rt._bf16_state()
        st["on"] = bool(on)
        # 切换精度时必须把另一条路径关掉，否则 fp16/bf16 会同时开着
        if hasattr(rt, "_fp16_state"):
            rt._fp16_state()["on"] = False
        if hasattr(rt, "tf32_enable"):
            rt.tf32_enable(False)
        return st
    if hasattr(rt, "_fp16_state") is False:
        raise RuntimeError("该后端没有 fp16 GEMM 支持（只有 CUDA 后端有）" +
                           "。修法：T.set_default_device('cuda') 后再用 amp")
    st = rt._fp16_state()
    st["on"] = bool(on)
    if hasattr(rt, "_bf16_state"):
        rt._bf16_state()["on"] = False
    if hasattr(rt, "f16_cache_enable"):
        rt.f16_cache_enable(bool(on) and bool(weight_cache))
    return st


def amp_on(dtype="auto", weight_cache=True):
    """打开 AMP。`dtype='auto'`（默认）按显卡能力自动选计算精度。

    V100（cc 7.0）→ fp16；A100/H100（cc≥8.0）→ bf16；都没有 → 自动保持 fp32。
    **存储**精度另由 `T.precision_policy()['storage']` 决定（默认 bf16，任何卡都支持）。
    """
    """打开 AMP（不用 with 时用这个）。"""
    _set(True, dtype, weight_cache)
    return amp_state()


def amp_off(dtype="fp16"):
    """关闭 AMP（回到全 fp32）。"""
    _set(False, dtype)
    return amp_state()


def amp_state():
    """当前 AMP 状态（给日志/断言用）。没装 CUDA 时返回 `on=False, available=False`，不抛异常。"""
    try:
        rt = _rt()
    except Exception as exc:
        return {"on": False, "available": False, "reason": str(exc)[:120], "cache": {}}
    f16 = rt._fp16_state() if hasattr(rt, "_fp16_state") else {"on": False}
    b16 = rt._bf16_state() if hasattr(rt, "_bf16_state") else {"on": False}
    t32 = rt.tf32_state() if hasattr(rt, "tf32_state") else {"on": False}
    cache = rt.f16_cache_stats() if hasattr(rt, "f16_cache_stats") else {}
    return {"on": bool(f16.get("on")) or bool(b16.get("on")) or bool(t32.get("on")),
            "fp16": bool(f16.get("on")), "bf16": bool(b16.get("on")),
            "tf32": bool(t32.get("on")),
            "available": True,
            "c32": bool(f16.get("c32", False)), "cache": cache}


def amp_invalidate():
    """参数被外部改写后调用：清空 fp16 权重影子（自定义优化器必须调）。"""
    rt = _rt()
    if hasattr(rt, "f16_cache_clear"):
        return rt.f16_cache_clear()
    return 0


class amp(object):
    """`with T.amp():` —— 打开低精度 GEMM，退出时恢复原状态。

    `dtype`：
      * `"fp16"`（默认）—— V100 也支持；带权重影子缓存。
      * `"bf16"` —— A100/H100 起才算真正加速。**V100 没有 bf16 硬件**：内核仍在，
        但 cuBLAS 会返回错误，运行时按设计**回退 fp32 并只警告一次**（不会算错）。
    """

    def __init__(self, enabled=True, dtype="fp16", weight_cache=True):
        kind = str(dtype).lower()
        if kind not in ("fp16", "float16", "bf16", "bfloat16", "tf32"):
            raise NotImplementedError("amp 只支持 fp16 / bf16 / tf32（收到 %r）" % (dtype,) +
                                      "。修法：dtype='fp16' / 'bf16' / 'tf32'")
        self.dtype = ("bf16" if kind in ("bf16", "bfloat16")
                      else ("tf32" if kind == "tf32" else "fp16"))
        self.enabled = bool(enabled)
        self.weight_cache = bool(weight_cache)
        self._prev = None

    def __enter__(self):
        self._prev = amp_state()
        _set(self.enabled, self.dtype, self.weight_cache)
        return self

    def __exit__(self, exc_type, exc, tb):
        # 恢复"进入前的状态"：原来开着的 dtype 重新打开，原来关着的就关掉。
        # 注意 `_set(False)` 会把 fp16/bf16/tf32 **三条路径一起关掉**，所以最后
        # 再单独按需恢复 tf32（它与 fp16/bf16 互斥，同一时刻最多一个为真）。
        if self._prev.get("fp16"):
            _set(True, "fp16", True)
        elif self._prev.get("bf16"):
            _set(True, "bf16", True)
        else:
            _set(False, "fp16")
        if self._prev.get("tf32"):
            _set(True, "tf32")
        return False


class _ScaleFactor(float):
    """float 的子类，同时可调用：`scaler.scale` 既是 float（ORV 既有用法）也可作 `scaler.scale(loss)`（torch 用法）."""

    def __call__(self, outputs=None, *a, **kw):
        if outputs is None:
            return float(self)
        return self._scaler._scale_outputs(outputs, *a, **kw) if self._scaler is not None else outputs

    def __new__(cls, value, scaler=None):
        obj = float.__new__(cls, float(value))
        obj._scaler = scaler
        return obj


class GradScaler(object):
    """torch.amp.GradScaler 兼容的梯度缩放器（PyT 迁移代码可直接照抄调用形状）。

    PyT 标准用法：:

        scaler.scale(loss).backward()
        scaler.step(opt)            # 内部先 unscale_（若未显式调用）；非有限则跳过 opt.step()
        scaler.update()             # 根据 found_inf 回退或增长 scale

    同时保留 ORV 既有用法：``scaler.scale`` 可当 float 读取（如 ``scaler.scale *= backoff``）、
    ``scaler.scale_loss(loss)``、``scaler.steps / skipped / _good``；``state_dict`` 的键与
    torch 兼容（scale/growth_factor/backoff_factor/growth_interval/_growth_tracker）并额外带
    ORV 计数（_good/skipped/steps）。

    可选 ``enabled=False``（torch 语义）：scale(loss) 原样返回、unscale_ 不动梯度、
    step(opt) 直接调 opt.step()、update 无操作、state_dict() → {}。
    """

    def __init__(self, init_scale=2.0 ** 16, growth_factor=2.0, backoff_factor=0.5,
                 growth_interval=2000, enabled=True):
        self._scale_f = float(init_scale)
        self._scale_obj = None
        self.growth_factor = float(growth_factor)
        self.backoff_factor = float(backoff_factor)
        self.growth_interval = int(growth_interval)
        self._enabled = bool(enabled)
        self._good = 0
        self.skipped = 0
        self.steps = 0
        self._per_opt = {}           # id(opt) -> found_inf (bool)
        self._unscaled = set()       # id(opt) 本 iteration 已显式 unscale_
        self._step_updated = False   # ORV 旧语义：step() 已做 backoff/growth（update() 不再重复）

    # ---- scale 属性：float 且可调用（scaler.scale 读取 / scaler.scale(loss) 调用）----
    @property
    def scale(self):
        if self._scale_obj is None:
            self._scale_obj = _ScaleFactor(self._scale_f, self)
        return self._scale_obj

    @scale.setter
    def scale(self, v):
        self._scale_f = float(v)
        self._scale_obj = None

    # ---- torch 兼容 API ----
    def is_enabled(self):
        return bool(self._enabled)

    def get_scale(self):
        """torch.amp.GradScaler.get_scale(): 当前 loss scale（float）。"""
        if not self._enabled:
            return 1.0
        return self._scale_f

    def get_growth_factor(self):
        return self.growth_factor

    def get_backoff_factor(self):
        return self.backoff_factor

    def get_growth_interval(self):
        return self.growth_interval

    def set_growth_factor(self, new_growth_factor):
        self.growth_factor = float(new_growth_factor)

    def set_backoff_factor(self, new_backoff_factor):
        self.backoff_factor = float(new_backoff_factor)

    def set_growth_interval(self, new_growth_interval):
        self.growth_interval = int(new_growth_interval)

    def _scale_outputs(self, outputs, *a, **kw):
        """torch.amp.GradScaler.scale(outputs): 把 loss（Tensor 或可迭代）乘上 scale；未启用则原样返回。"""
        if not self._enabled:
            return outputs
        s = self._scale_f
        if isinstance(outputs, (list, tuple)):
            items = [o * s if hasattr(o, "data") or hasattr(o, "to_numpy") else o * s
                     for o in outputs]
            return type(outputs)(items) if isinstance(outputs, tuple) else items
        return _as_tensor(outputs) * s

    def scale_loss(self, loss):
        """ORV 既有名（等同 torch 的 scaler.scale(loss)）；未启用则原样返回。"""
        return self._scale_outputs(loss)

    # ---- 反缩放 + 检查 ----
    def _params_of(self, opt_or_params):
        if isinstance(opt_or_params, (list, tuple)):
            return list(opt_or_params)
        ps = getattr(opt_or_params, "param_groups", None)
        if ps is not None:
            out = []
            for g in ps:
                out.extend(g.get("params", []) if isinstance(g, dict) else g)
            return out
        ps = getattr(opt_or_params, "params", None)
        return list(ps) if ps is not None else []

    def _unscale_params(self, params):
        bad = False
        for p in params:
            g = getattr(p, "grad", None)
            if g is None:
                continue
            if hasattr(g, "to_numpy"):
                arr = np.asarray(g.to_numpy(), np.float32)
            else:
                arr = np.asarray(g, np.float32)
            if not np.all(np.isfinite(arr)):
                bad = True
                continue
            scaled = arr / np.float32(self._scale_f)
            try:
                if hasattr(g, "_gpu") and getattr(g, "_gpu", None) is not None:
                    p.grad = _as_tensor(scaled.astype(np.float32)).to("cuda")
                else:
                    p.grad = scaled.astype(np.float32)
            except Exception:
                p.grad = scaled.astype(np.float32)
        return bad

    def unscale_(self, opt_or_params):
        """torch.amp.GradScaler.unscale_(opt)：把梯度除回原尺度并记 found_inf。

        兼容 ORV 旧签名（传 params 列表，返回 bool 是否发现非有限）。传 optimizer 时返回 None
        以兼容 torch 的调用形状（但内部记录 found_inf 供 step/update 使用）。
        """
        if not self._enabled:
            return None if not isinstance(opt_or_params, (list, tuple)) else False
        params = self._params_of(opt_or_params)
        bad = self._unscale_params(params)
        if isinstance(opt_or_params, (list, tuple)):
            return bool(bad)
        oid = id(opt_or_params)
        self._per_opt[oid] = bool(bad)
        self._unscaled.add(oid)
        return None

    def is_finite(self, params):
        """Read-only finite check (no unscale / no grad rewrite); True if all grads finite."""
        for p in params:
            g = getattr(p, "grad", None)
            if g is None:
                continue
            arr = g.to_numpy() if hasattr(g, "to_numpy") else g
            if not np.all(np.isfinite(np.asarray(arr, np.float32))):
                return False
        return True

    def step(self, opt, params=None, *args, **kwargs):
        """torch.amp.GradScaler.step(opt)：先 unscale（若未显式 unscale）→ 非有限则跳过 opt.step()。

        Returns True 正常步 / False 跳过（ORV 既有返回约定）；同时记录 found_inf 供 update() 用。
        未启用（enabled=False）时直接 opt.step()。
        """
        if not self._enabled:
            r = opt.step(*args, **kwargs) if (args or kwargs) else opt.step()
            return r
        if "closure" in kwargs:
            raise RuntimeError("GradScaler.step 不支持 closure 参数（同 torch）"
                               + "。修法：去掉 closure 或先 scaler.unscale_(opt) 自行处理")
        oid = id(opt)
        if params is not None:
            plist = list(params)
        else:
            plist = self._params_of(opt)
        if oid in self._unscaled:
            bad = self._per_opt.get(oid, False)
        else:
            bad = self._unscale_params(plist)
            self._per_opt[oid] = bool(bad)
            self._unscaled.add(oid)
        if bad:
            self.skipped += 1
            self._good = 0
            self.scale = self._scale_f * self.backoff_factor
            if hasattr(opt, "zero_grad"):
                try:
                    opt.zero_grad()
                except Exception:
                    pass
            self._last_step_updated = True
            self._per_opt = {}
            self._unscaled = set()
            return False
        ret = opt.step(*args, **kwargs) if (args or kwargs) else opt.step()
        self.steps += 1
        self._good += 1
        if self._good >= self.growth_interval:
            self.scale = self._scale_f * self.growth_factor
            self._good = 0
        self._last_step_updated = True
        self._per_opt = {}
        self._unscaled = set()
        return True

    def update(self, new_scale=None):
        """torch.amp.GradScaler.update(new_scale=None): 按 found_inf 回退 / 连续正常达 interval 则增长。

        与 ORV 旧语义兼容：若本 iteration 已调用 step()（旧路径在 step 内做 backoff/growth），
        update() 不重复调整——只清理状态并返回当前 scale（旧测试断言 `update() > 0`）。
        """
        if not self._enabled:
            return None
        if getattr(self, "_last_step_updated", False) and new_scale is None:
            self._per_opt = {}
            self._unscaled = set()
            self._last_step_updated = False
            return self._scale_f
        if new_scale is not None:
            nv = float(new_scale.to_numpy().reshape(-1)[0]) if hasattr(new_scale, "to_numpy") else float(new_scale)
            if not np.isfinite(nv) or nv <= 0:
                raise ValueError("GradScaler.update: new_scale 必须是正的有限数，收到 %r" % (new_scale,))
            self.scale = nv
        elif len(self._per_opt) == 0:
            # 兼容 ORV 旧语义：从未 step/unscale 过就 update（例如手动 scale_loss + backward 后）
            if self._good >= self.growth_interval:
                self.scale = self._scale_f * self.growth_factor
                self._good = 0
        else:
            found_inf = any(self._per_opt.values())
            if found_inf:
                self.scale = self._scale_f * self.backoff_factor
                self._good = 0
            elif self._good >= self.growth_interval:
                self.scale = self._scale_f * self.growth_factor
                self._good = 0
        self._per_opt = {}
        self._unscaled = set()
        self._last_step_updated = False
        return self._scale_f

    def state_dict(self):
        if not self._enabled:
            return {}
        return {
            "scale": float(self._scale_f),
            "growth_factor": float(self.growth_factor),
            "backoff_factor": float(self.backoff_factor),
            "growth_interval": int(self.growth_interval),
            "_growth_tracker": int(self._good),
            "_good": int(self._good),
            "skipped": int(self.skipped),
            "steps": int(self.steps),
        }

    def load_state_dict(self, state_dict):
        """Restore state saved by :meth:`state_dict` (validates instead of guessing)."""
        if not isinstance(state_dict, dict):
            raise TypeError("load_state_dict 需要 dict，收到 %s" % type(state_dict).__name__)
        for k in ("scale", "growth_factor", "backoff_factor", "growth_interval"):
            if k not in state_dict:
                raise KeyError("GradScaler state 缺字段 %r。修法：使用 GradScaler.state_dict() 的完整结果" % k)
        scale = float(state_dict["scale"])
        growth_factor = float(state_dict["growth_factor"])
        backoff_factor = float(state_dict["backoff_factor"])
        growth_interval = int(state_dict["growth_interval"])
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("GradScaler scale 必须为正的有限数，收到 %r" % (state_dict["scale"],))
        if not np.isfinite(growth_factor) or growth_factor <= 1.0:
            raise ValueError("growth_factor 必须 > 1.0，收到 %r" % (state_dict["growth_factor"],))
        if not np.isfinite(backoff_factor) or not (0.0 < backoff_factor <= 1.0):
            raise ValueError("backoff_factor 必须在 (0, 1]，收到 %r" % (state_dict["backoff_factor"],))
        if growth_interval < 1:
            raise ValueError("growth_interval 必须 >= 1，收到 %r" % (state_dict["growth_interval"],))
        good = state_dict.get("_growth_tracker", state_dict.get("_good", 0))
        good = int(good)
        if good < 0:
            raise ValueError("_growth_tracker 不能为负，收到 %r" % (good,))
        self.scale = scale
        self.growth_factor = growth_factor
        self.backoff_factor = backoff_factor
        self.growth_interval = growth_interval
        self._good = good
        self.skipped = int(state_dict.get("skipped", 0))
        self.steps = int(state_dict.get("steps", 0))
        self._per_opt = {}
        self._unscaled = set()
        self._last_step_updated = False
        return self


def clip_grad_norm_amp(params, max_norm, scaler):
    """AMP-aware gradient clipping: unscale first, then L2 clip. Returns (ok, norm).

    PyT convention: ``scaler.unscale_(opt)`` must happen before ``clip_grad_norm_``
    (clipping scaled grads would compute the wrong norm / clip wrong).
    ``ok=False`` means a non-finite gradient was found: grads were unscaled in
    place but NOT clipped and ``scaler`` scale was backed off (skip step).
    When ``ok=True`` grads are unscaled + clipped in place and the pre-clip norm
    of the unscaled grads is returned.
    """
    params = list(params)
    bad = scaler.unscale_(params)
    if bad:
        scaler.scale *= scaler.backoff_factor
        scaler._good = 0
        scaler.skipped += 1
        return False, float("nan")
    from .nn_ops import clip_grad_norm_ as _clip
    total = 0.0
    max_norm = float(max_norm) if max_norm is not None else None
    if max_norm is not None and max_norm > 0:
        try:
            from . import _as_tensor  # noqa: F401
            import numpy as _np
            # compute global norm over unscaled grads (float64 accumulate)
            sq = 0.0
            for p in params:
                g = getattr(p, "grad", None)
                if g is None:
                    continue
                arr = np.asarray(g.to_numpy() if hasattr(g, "to_numpy") else g, np.float64)
                sq += float(np.sum(arr * arr))
            total = float(np.sqrt(sq))
            if total > max_norm:
                scale = max_norm / (total + 1e-6)
                for p in params:
                    g = getattr(p, "grad", None)
                    if g is None:
                        continue
                    try:
                        if hasattr(g, "_gpu") and g._gpu is not None:
                            from . import _cuda as _get_cuda
                            _get_cuda().scale_inplace(g._gpu, float(scale))
                            continue
                    except Exception:
                        pass
                    p.grad = np.asarray(g, np.float32) * np.float32(scale)
        except Exception:
            raise
    return True, total
