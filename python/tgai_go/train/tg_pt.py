# -*- coding: utf-8 -*-
"""R191 — `.TG` ↔ `.pt` 互转（tg_save/tg_load ↔ torch.save/torch.load）。

补 `TG_DUAL_MODE_GENERAL_OBJECT_20261222.md` 里列为「尚未做」的 `TGArchive→.pt` 互转：

    tg_to_pt(tg_path, pt_path, *, allow_objects=False, map_location=None)
    pt_to_tg(pt_path, tg_path, *, weights_only=True, allow_objects=None,
             map_location="cpu", metadata=None)

约定
----
* `torch.Tensor`（含 `nn.Parameter`）↔ `numpy.ndarray`；dtype 保持（float32/float64/
  int64/bool 等）。bfloat16 等 numpy 无对应 dtype 的 → 转 float32 并记 limitations。
* 容器：dict / list / tuple 递归；标量原样（int/float/bool/str/None/bytes）。
* 安全边界与 tg_archive 一致：`pt_to_tg(weights_only=True)` 只接受 torch 的
  weights-only 安全对象（tensor + 基础容器/标量）；`tg_load` 默认也不会反序列化 PKL。
"""
import numpy as np

__all__ = ["tg_to_pt", "pt_to_tg", "to_numpy_tree", "to_torch_tree"]

_CONTAINERS = (dict, list, tuple)


def to_numpy_tree(obj):
    """递归：torch.Tensor → numpy ndarray（其他对象原样）。"""
    import torch
    if isinstance(obj, torch.Tensor):
        t = obj.detach().cpu()
        if t.dtype in (torch.bfloat16,):
            return t.float().numpy()
        return t.numpy()
    if isinstance(obj, dict):
        return {k: to_numpy_tree(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [to_numpy_tree(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(to_numpy_tree(v) for v in obj)
    return obj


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
             map_location="cpu", metadata=None):
    """读 `torch.save` 的 `.pt` → 写 `.TG` 归档（tg_save）。返回写出路径。

    weights_only=True（默认）走 torch 的安全载荷；False 才允许任意 pickle 对象
    （此时 tg_save 需要 allow_objects=True 才能安全落盘/回读）。
    """
    import torch
    from .tg_archive import tg_save

    try:
        obj = torch.load(pt_path, map_location=map_location, weights_only=bool(weights_only))
    except Exception:
        if weights_only:
            raise
        obj = torch.load(pt_path, map_location=map_location, weights_only=False)
    np_obj = to_numpy_tree(obj)
    if allow_objects is None and not weights_only:
        allow_objects = True
    tg_save(tg_path, np_obj, allow_objects=allow_objects, metadata=metadata)
    return tg_path
