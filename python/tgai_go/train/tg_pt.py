# -*- coding: utf-8 -*-
"""R191/R249 — `.TG` ↔ `.pt` 互转（tg_save/tg_load ↔ torch.save/torch.load）。

补 `TG_DUAL_MODE_GENERAL_OBJECT_20261222.md` 里列为「尚未做」的 `TGArchive→.pt` 互转：

    tg_to_pt(tg_path, pt_path, *, allow_objects=False, map_location=None)
    pt_to_tg(pt_path, tg_path, *, weights_only=True, allow_objects=None,
             map_location="cpu", metadata=None, strict=False)

约定
----
* `torch.Tensor`（含 `nn.Parameter`）↔ `numpy.ndarray`；dtype 保持（float32/float64/
  int64/bool 等）。bfloat16 等 numpy 无对应 dtype 的 → 转 float32 并记 limitations。
* **R249 bf16 不静默**：numpy 没有 bfloat16 dtype；torch.bfloat16 → float32 是**数值
  精确**的（每个 bf16 值都能被 fp32 精确表示），但 dtype 标签 / 16-bit 存储身份丢失。
  - `to_numpy_tree(..., limitations=[...])` 把每处降级记为结构化 dict：
    `{"kind": "dtype_downgrade", "from": "torch.bfloat16", "to": "float32",
      "path": "$.w", "lossless": False, "note": ...}`；
  - `pt_to_tg` 会写 `UserWarning`，并把 limitations 落进归档 `ARC["limitations"]`
    （`tg_inspect(path)["limitations"]` 可读）；
  - `strict=True` 时 `to_numpy_tree` / `pt_to_tg` 直接抛 `TypeError` 拒绝降级，
    不会写出任何文件。
  - 直接调用 `to_numpy_tree(obj)` 且不传 `limitations` 时也会发 `UserWarning`
    （仍可 `strict=True` 拒绝）。
* 容器：dict / list / tuple 递归；标量原样（int/float/bool/str/None/bytes）。
* numpy 标量（np.float32/np.int64/np.bool_/…）与 0-d ndarray：
  - `to_numpy_tree` 保持原样；`tg_save` 现以 safe `npscalar` 节点无损编码（不再因
    np 标量自动降级为 PKL）；0-d ndarray 保持 shape=()；
  - `to_torch_tree` 仍把 numpy 标量转成 Python 标量（torch.save 能存，权重对拍直观），
    0-d ndarray → 0-d torch.Tensor（shape=()）。
* 安全边界与 tg_archive 一致：`pt_to_tg(weights_only=True)` 只接受 torch 的
  weights-only 安全对象（tensor + 基础容器/标量）；`tg_load` 默认也不会反序列化 PKL。
"""
import warnings

import numpy as np

__all__ = ["tg_to_pt", "pt_to_tg", "to_numpy_tree", "to_torch_tree"]

_CONTAINERS = (dict, list, tuple)


def _dtype_downgrade_note(path, frm="torch.bfloat16", to="float32"):
    return {"kind": "dtype_downgrade", "from": frm, "to": to, "path": path,
            "lossless": False,
            "note": "numpy 无 bfloat16 dtype；数值可精确表示为 float32，但 dtype 标签丢失"}


def _child_key_path(path, key):
    return ("%s.%s" % (path, key)) if isinstance(key, str) else ("%s[%r]" % (path, key))


def _fmt_limitations(lims, n=4):
    parts = []
    for x in lims[:n]:
        if isinstance(x, dict):
            parts.append("%s:%s->%s" % (x.get("path", "?"), x.get("from", "?"),
                                        x.get("to", "?")))
        else:
            parts.append(str(x))
    if len(lims) > n:
        parts.append("...")
    return ", ".join(parts)


def to_numpy_tree(obj, *, limitations=None, strict=False):
    """递归：torch.Tensor → numpy ndarray（其他对象原样）。

    ``limitations``：可选 list；torch.bfloat16 被转成 float32 时追加结构化记录
    （``kind/path/from/to/lossless``）。``strict=True``：遇到 bfloat16 直接抛
    TypeError 而不是降级。两者都不给且遇到 bfloat16 时会发 UserWarning（不静默）。
    """
    import torch

    def _conv(x, path):
        if isinstance(x, torch.Tensor):
            t = x.detach().cpu()
            if t.dtype == torch.bfloat16:
                if strict:
                    raise TypeError(
                        "to_numpy_tree(strict=True): %s 为 torch.bfloat16，numpy 无 bfloat16 "
                        "dtype，拒绝降级为 float32。修法：显式 .float() 并自担 dtype 丢失，"
                        "或 strict=False 记录 limitations" % path)
                note = _dtype_downgrade_note(path)
                if limitations is not None:
                    limitations.append(note)
                else:
                    warnings.warn(
                        "to_numpy_tree: %s 为 torch.bfloat16，已转 float32（数值精确但 dtype "
                        "标签丢失）。传 limitations=[] 可收集结构化记录，strict=True 可拒绝"
                        % path, UserWarning, stacklevel=3)
                return t.float().numpy()
            return t.numpy()
        if isinstance(x, dict):
            return {k: _conv(v, _child_key_path(path, k)) for k, v in x.items()}
        if isinstance(x, list):
            return [_conv(v, "%s[%d]" % (path, i)) for i, v in enumerate(x)]
        if isinstance(x, tuple):
            return tuple(_conv(v, "%s[%d]" % (path, i)) for i, v in enumerate(x))
        return x

    return _conv(obj, "$")


def to_torch_tree(obj):
    """递归：numpy ndarray → torch.Tensor（其他对象原样）。

    numpy scalar（np.float32 等）→ python 标量（torch.save 能存但权重对拍更直观）。
    """
    import torch
    if isinstance(obj, np.ndarray):
        # 0-d ndarray: np.ascontiguousarray 会把 shape () 提升成 (1,) → 只有非连续才转
        arr = obj if obj.flags.c_contiguous else np.ascontiguousarray(obj)
        return torch.from_numpy(arr)
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, dict):
        return {k: to_torch_tree(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [to_torch_tree(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(to_torch_tree(v) for v in obj)
    return obj


def tg_to_pt(tg_path, pt_path, *, allow_objects=False, map_location=None):
    """读 `.TG` 归档（tg_save 产物）→ 写 `torch.save` 兼容的 `.pt`。返回写出路径。"""
    import torch
    from .tg_archive import tg_load

    obj = tg_load(tg_path, weights_only=not allow_objects, allow_objects=allow_objects,
                  map_location=map_location)
    out = to_torch_tree(obj)
    torch.save(out, pt_path)
    return pt_path


def pt_to_tg(pt_path, tg_path, *, weights_only=True, allow_objects=None,
             map_location="cpu", metadata=None, strict=False):
    """读 `torch.save` 的 `.pt` → 写 `.TG` 归档（tg_save）。返回写出路径。

    weights_only=True（默认）走 torch 的安全载荷；False 才允许任意 pickle 对象
    （此时 tg_save 需要 allow_objects=True 才能安全落盘/回读）。

    R249：torch.bfloat16 → float32 会收集为 limitations（写进 ARC.limitations）并发
    UserWarning；``strict=True`` 直接抛 TypeError 且不写文件。其他不可 pickling 的
    行为与旧版一致；如 torch.load 得到 safe 不可编码对象而 tg_save 自动降级 PKL，
    tg_save 会发 UserWarning（strict=True 时禁止自动降级）。返回 `tg_path`（兼容）。
    """
    import torch
    from .tg_archive import tg_save

    try:
        obj = torch.load(pt_path, map_location=map_location, weights_only=bool(weights_only))
    except Exception:
        if weights_only:
            raise
        obj = torch.load(pt_path, map_location=map_location, weights_only=False)
    lims = []
    np_obj = to_numpy_tree(obj, limitations=lims, strict=strict)
    if allow_objects is None and not weights_only:
        allow_objects = True
    if lims:
        warnings.warn(
            "pt_to_tg: %d 处 torch.bfloat16 已转 float32 存入 safe TG（数值精确但 dtype 标签"
            "丢失）：%s。limitations 已写入 ARC，可用 tg_inspect(path)['limitations'] 查看；"
            "strict=True 可拒绝此类降级"
            % (len(lims), _fmt_limitations(lims)), UserWarning, stacklevel=2)
    tg_save(tg_path, np_obj, allow_objects=allow_objects, metadata=metadata,
            strict=strict, extra_limitations=lims)
    return tg_path
