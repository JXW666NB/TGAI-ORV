# R191 — `.TG` ↔ `.pt` 互转（补上 TG 设计中「尚未做」的一项）

`TG_DUAL_MODE_GENERAL_OBJECT_20261222.md` 的待办里列着「TGArchive→.pt 互转」。本轮补上：
**新增 `python/tgai_go/train/tg_pt.py`**（仅依赖 numpy + 可选 torch）+ `tests/test_tg_pt_r191.py`（4 passed）。

## API

| 函数 | 作用 |
|---|---|
| `tg_to_pt(tg_path, pt_path, *, allow_objects=False, map_location=None)` | tg_load → numpy → torch.Tensor（递归）→ `torch.save` |
| `pt_to_tg(pt_path, tg_path, *, weights_only=True, allow_objects=None, map_location="cpu", metadata=None)` | `torch.load` → numpy → `tg_save` 归档 |
| `to_numpy_tree` / `to_torch_tree` | 递归容器转换（dict/list/tuple；numpy scalar → python 标量；bfloat16→float32） |

## 语义/安全边界（与 tg_archive 一致）
- `pt_to_tg(weights_only=True)`（默认）只接受 torch 的安全载荷（tensor + 基础容器/标量）→ 落 `SEC_OBJ`（``mode=safe``，LOAD 不需要 pickle）；
- 带任意 Python 对象的 `.pt`：`weights_only=True` 会抛错；显式 `weights_only=False` → 默认 `allow_objects=True` → 落 `SEC_PICKLE`（`requires_objects=True`）；
  `tg_load` 默认仍拒 PKL，必须 `allow_objects=True`（等价于 `torch.load(weights_only=False)`）。
- dtype 保持（float32/float64/int64/bool 实测）；tuple/list/dict 嵌套往返保持类型。

## 验证（本地 CPU，4 passed；torch 2.6）
- pt→tg→pt 往返：`torch.equal` 逐位一致（w/b/emb）+ 标量/str 保持；`tg_inspect` 为 TG4 archive、mode=safe
- 嵌套容器 + 4 种 dtype 往返；tuple/list 类型保持
- ORV state_dict（numpy）→ tg_save → tg_to_pt → torch.load：逐元素相等
- weights_only 安全边界：自定义对象不降级；allow_objects 往返成功

## 下一步
- `ckpt.save_checkpoint` 单文件 `.TG` 迁移（现为 `params/*.npy` + opt 等）；
- ORV 训练 state_dict 端到端（v3_pretrain 存出 → .TG → .pt）实测。
