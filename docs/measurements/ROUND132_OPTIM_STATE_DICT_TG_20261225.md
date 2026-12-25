# R132 — 优化器 `state_dict()` / `load_state_dict()` + `.TG` 归档往返（`.TG` 通用对象序列化补缺）

> 用户重申：`.TG` 必须成为通用对象序列化格式——state_dict、整模型、优化器状态、超参、任意 Python 对象都要能存/取/续。
> 本轮做 `.TG` 端到端审计 + 补缺。

## 0. `.TG` 审计结果（审计脚本 `_r52_5090/r132_tg_audit.py`）

| 场景 | 结果 |
|---|---|
| `tmp = model.state_dict()`（dict[str→Tensor]）→ `tg_save` → `tg_load` | ✅ safe 模式；值逐位相等（load 回 numpy ndarray）；`load_state_dict(loaded)` 可用 |
| 整个模型 `T.nn.Linear` → `tg_save`（默认自动 pickle 模式，requires_objects=True）；`tg_load` 默认**拒绝**（TypeError 提示 allow_objects=True）；`allow_objects=True` → 可前向 | ✅ |
| 超参 dict（含 tuple/bool/float/str）→ safe 模式往返 | ✅ 完全相等 |
| 任意自定义对象 / dataclass → 自动 pickle 模式（allow_objects=True 可读） | ✅ |
| **优化器状态** | ❌ **AdamW/LAMB/Muon/Adafactor/Lion/SGD 全都没有 `state_dict()` / `load_state_dict()`**（torch 每个 optimizer 都有）→ 无法 `tg_save(opt.state_dict())`、无法续训 |
| ORV Tensor 直接 tg_save → 读回是 numpy ndarray（文档化行为） | ✅（已记录） |
| lambda 等不可 pickle 对象 → 报错（clear） | ✅ |

=> 本轮补 **优化器 state_dict**，并把 `.TG` 往返 + 续训一致性打通。

## 1. 新增（`__init__.py` 末尾 R132 块，挂到 `_Optim`）

`_Optim.state_dict()` → `{"state": {i: {...}}, "param_groups": [{...}], "optimizer": "<cls>", "format": "orv_optim_state_dict/1"}`

- **AdamW / LAMB 用 torch 键名**：`state[i] = {"step": int, "exp_avg": ndarray, "exp_avg_sq": ndarray}`（= ORV 的 m/v）；
  `param_groups[0] = {"lr", "betas": (b1,b2), "eps", "weight_decay", "amsgrad": False, "maximize": False, "params": [0..n-1]}`
  → **可直接喂给 `torch.optim.AdamW.load_state_dict`**（实测 torch 读了我们的 state 后 step 与 ORV 一致，diff 6e-8）。
- **其它 ORV optimizer（Muon/Adafactor/Lion/SGD）**：`state[i]` 用 ORV 属性名（`buf/_adam_m/_adam_v`, `m`, `row/col/sq/mom`, `_started` …），
  `param_groups[0]` 收标量超参 + `params: [0..n-1]`。
- 值都是 numpy 数组 / 标量 / None → `.TG` **safe 模式**可存（不触发 pickle）；`tg_load` 回来的 numpy 可直接 `load_state_dict`。
- `load_state_dict(sd)`：校验 format 与 optimizer 类型；恢复超参（含 `t`）；逐参数恢复状态；CUDA 缓冲走 `rt.h2d`（未在 GPU 验证）。

## 2. 验证（`tests/test_optim_state_dict_r132.py` **5 passed**）

1. AdamW state_dict 形状：format/optimizer/state 键 `{step, exp_avg, exp_avg_sq}`/param_groups 的 betas、eps、weight_decay。
2. **`.TG` 往返 + 续训一致**：3 步 → `tg_save(state_dict)`（safe 模式）→ `tg_load` → 新建 opt（故意错 lr）`load_state_dict` →
   再 2 步 == 未中断 5 步（atol 1e-7）；且 t 由 3 → 5。**torch 交叉验证**：用同一 sd 喂 `torch.optim.AdamW.load_state_dict` →
   2 步结果与 ORV 一致（rtol 1e-5，实测 diff 6e-8）。另测：ORV AdamW 5 步 vs torch AdamW 5 步 = 1.2e-7。
3. LAMB state_dict → safe `.TG` 往返 → 恢复 lr/t。
4. Muon / Lion / SGD(momentum) / Adafactor：state_dict → safe `.TG` → 新 opt `load_state_dict` → 再 1 步 == 原 opt（atol 1e-6）。
5. 坏输入：无 format、optimizer 类型不匹配 → ValueError。

## 3. 全量回归

- 本机全量：**1773 passed, 114 skipped, 23 failed**（同批 pre-existing；较 R131 的 1768 +5 = 新测试）。

## 4. 边界

- CPU 状态（numpy）本轮实测；CUDA 缓冲的 d2h/h2d 转换代码已写但**未在 GPU 验证**。
- `load_state_dict` 按「参数顺序一致」恢复（同 torch 的按 index 语义）；不支持 param_groups 拆分（ORV optimizer 没有 param_groups 概念）。
- AdamW/LAMB 的 `state[i]` 是 torch 键名，可直接与 torch state_dict 互转；其它 ORV optimizer 不是 torch 兼容键名。
- 未改 `opt_fp16mv.save_opt_states` / `ckpt.py`（v3 训练检查点仍走原目录 npz 路径，未迁移到 `.TG`）。
