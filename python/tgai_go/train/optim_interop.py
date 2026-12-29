# -*- coding: utf-8 -*-
"""R249: optimizer state_dict interop between ORV and ``torch.optim``.

ORV optimizers expose a torch-*shaped* envelope via ``state_dict()``, but carry an
ORV ``format`` tag and store buffers as numpy arrays / ``step`` as int.  That is
great for ``.TG`` safe serialization but torch's ``Optimizer.load_state_dict``
expects tensors (and no extra ``format`` key), so a direct handoff failed in the
R248 audit.  These two helpers make the exchange explicit and lossless for
AdamW/LAMB-style states (other ORV optimizers pass their state keys through as
tensors too; torch has no built-in equivalent for them).

    import tgai_go.train as T
    tsd = T.optim_state_to_torch(orv_opt.state_dict())     # -> torch.optim.AdamW.load_state_dict
    osd = T.optim_state_from_torch(torch_opt.state_dict())  # -> ORV opt.load_state_dict / tg_save

Boundaries: CPU<->CPU state conversion by default; ``map_location="cuda"`` moves
returned tensors for ``to_torch``.  bfloat16 torch state tensors are converted to
float32 (numpy has no bfloat16; recorded limitation, same as ``tg_pt``).  This is
state-dict-level interop, not runtime sharing of optimizer objects.
"""
from __future__ import annotations

import numpy as np

__all__ = ["optim_state_to_torch", "optim_state_from_torch"]

_ORV_FORMAT = "orv_optim_state_dict/1"
#: torch.optim.AdamW requires these keys to exist in each param_group; fill safe
#: defaults if an ORV dict (e.g. one from an older/other optimizer) lacks them.
_ADAMW_PG_DEFAULTS = {
    "lr": 1e-3, "betas": (0.9, 0.999), "eps": 1e-8, "weight_decay": 1e-2,
    "amsgrad": False, "maximize": False,
}


def _is_tensor_like(v):
    return hasattr(v, "detach") and hasattr(v, "cpu") and hasattr(v, "numpy")


def _to_torch_value(v, map_location="cpu"):
    import torch
    if _is_tensor_like(v):
        t = v.detach().clone()
    elif isinstance(v, np.ndarray):
        t = torch.from_numpy(np.array(v, copy=True))
    elif isinstance(v, np.generic) and not isinstance(v, (np.bytes_, np.str_)):
        t = torch.tensor(v.item())
    else:
        return v
    if map_location not in (None, "cpu", "cpu:0"):
        t = t.to(map_location)
    return t


def _to_numpy_value(v):
    import torch
    if torch.is_tensor(v):
        t = v.detach().cpu()
        if t.dtype == torch.bfloat16:
            t = t.float()
        return t.numpy().copy()
    if isinstance(v, np.ndarray):
        return np.array(v, copy=True)
    if isinstance(v, np.generic):
        return v.item()
    return v


def optim_state_to_torch(sd, *, map_location="cpu"):
    """ORV optimizer.state_dict() -> torch.optim-style {"state", "param_groups"}.

    ``step`` becomes a 0-d float32 tensor (matching torch.optim.AdamW); arrays and
    numpy scalars become tensors; Python scalars stay scalars.  The ORV ``format``
    tag is dropped so torch's ``load_state_dict`` accepts the dict.
    """
    import torch
    if not isinstance(sd, dict) or "state" not in sd or "param_groups" not in sd:
        raise ValueError("optim_state_to_torch: 需要含 state/param_groups 的 dict。"
                         "修法：传 optimizer.state_dict() 或本模块的返回值")
    fmt = sd.get("format")
    if fmt is not None and fmt != _ORV_FORMAT:
        raise ValueError("optim_state_to_torch: 不支持的 format=%r。修法：传 "
                         "orv_optim_state_dict/1 或去掉 format 的 torch state_dict" % (fmt,))
    state = {}
    raw_state = sd["state"]
    items = raw_state.items() if isinstance(raw_state, dict) else enumerate(raw_state)
    for k, ent in items:
        if not isinstance(ent, dict):
            raise ValueError("optim_state_to_torch: state[%r] 不是 dict。修法：检查 state_dict 结构" % (k,))
        out = {}
        for name, v in ent.items():
            if name == "step":
                if torch.is_tensor(v):
                    if v.numel() != 1:
                        raise ValueError("step 必须是 0-d/单元素张量。修法：检查优化器 state_dict 的 step 字段")
                    out[name] = v.detach().to("cpu", dtype=torch.float32).reshape(()).clone()
                else:
                    out[name] = torch.tensor(float(v), dtype=torch.float32)
            else:
                out[name] = _to_torch_value(v, map_location)
        state[int(k)] = out
    pgs = []
    for pg in sd["param_groups"]:
        if not isinstance(pg, dict):
            raise ValueError("optim_state_to_torch: param_groups 元素不是 dict。修法：检查 state_dict 结构")
        g = dict(pg)
        g["params"] = [int(x) for x in pg.get("params", [])]
        for k in ("lr", "weight_decay"):
            if k in g and g[k] is not None:
                g[k] = float(g[k])
        if "eps" in g and g["eps"] is not None:
            g["eps"] = float(g["eps"])
        if "betas" in g and g["betas"] is not None:
            g["betas"] = tuple(float(x) for x in g["betas"])
        for k, v in list(g.items()):
            if _is_tensor_like(v):
                g[k] = v.detach().to("cpu").clone() if map_location in (None, "cpu", "cpu:0") else v.detach().to(map_location).clone()
        pgs.append(g)
    return {"state": state, "param_groups": pgs}


def optim_state_from_torch(sd, *, optimizer=None):
    """torch.optim-style state_dict -> ORV optimizer_state_dict/1.

    Converts tensor states to numpy arrays; ``step`` tensor/scalar -> int; keeps
    param_groups (with ``params`` as int list).  ``optimizer`` defaults to the
    input's own tag or ``"AdamW"``.
    """
    import torch
    if not isinstance(sd, dict) or "state" not in sd or "param_groups" not in sd:
        raise ValueError("optim_state_from_torch: 需要含 state/param_groups 的 dict。"
                         "修法：传 torch.optim 的 state_dict()")
    opt_name = optimizer or sd.get("optimizer") or "AdamW"
    state = {}
    raw_state = sd["state"]
    items = raw_state.items() if isinstance(raw_state, dict) else enumerate(raw_state)
    for k, ent in items:
        if not isinstance(ent, dict):
            raise ValueError("optim_state_from_torch: state[%r] 不是 dict。修法：检查 state_dict 结构" % (k,))
        out = {}
        for name, v in ent.items():
            if name == "step":
                if torch.is_tensor(v):
                    if v.numel() != 1:
                        raise ValueError("step 必须是 0-d/单元素张量。修法：检查优化器 state_dict 的 step 字段")
                    out[name] = int(v.detach().cpu().item())
                elif isinstance(v, (int, float, np.integer, np.floating)) or v is None:
                    out[name] = int(v) if v is not None else 0
                else:
                    raise ValueError("step 类型不支持: %r。修法：用 int/float/0-d tensor 表示 step" % (type(v),))
            else:
                out[name] = _to_numpy_value(v)
        state[int(k)] = out
    pgs = []
    for pg in sd["param_groups"]:
        if not isinstance(pg, dict):
            raise ValueError("optim_state_from_torch: param_groups 元素不是 dict。修法：检查 state_dict 结构")
        g = {}
        for k, v in pg.items():
            if k == "params":
                g["params"] = [int(x) for x in v]
            elif torch.is_tensor(v):
                g[k] = int(v.item()) if v.numel() == 1 else _to_numpy_value(v)
            elif isinstance(v, np.ndarray):
                g[k] = np.array(v, copy=True)
            elif isinstance(v, (list, tuple)):
                g[k] = tuple(v) if isinstance(v, tuple) else list(v)
            else:
                g[k] = v
        for k, dv in _ADAMW_PG_DEFAULTS.items():
            if k not in g:
                g[k] = dv
        pgs.append(g)
    return {"state": state, "param_groups": pgs,
            "optimizer": str(opt_name), "format": _ORV_FORMAT}
