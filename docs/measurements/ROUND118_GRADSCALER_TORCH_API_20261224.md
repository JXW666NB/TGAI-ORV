# R118 — `T.GradScaler` 对齐 `torch.amp.GradScaler` 的 API 与调用形状

> 用户要求「直接照搬 PyT 的方法和语义」「真 AMP 补齐」。审 `amp_api.GradScaler` 发现它**不兼容 torch 的调用形状**：
> 上游代码照搬 PyTorch 的
> ```python
> scaler = torch.amp.GradScaler()
> scaler.scale(loss).backward()
> scaler.step(opt); scaler.update()
> ```
> 在 ORV 里会失败：`scaler.scale` 是 **float 属性**（`'float' object is not callable`），ORV 用自定义名 `scale_loss`；
> torch 的 `is_enabled/get_growth_factor/set_*/update(new_scale=)/enabled=False` 都缺。
> （torch 2.13 源码 `torch/amp/grad_scaler.py` 逐方法核对后实现。）

## 1. 改动（`amp_api.py`：重写 `GradScaler` 类，`_ScaleFactor(float)` 辅助类）

| torch API | ORV 实现 |
|---|---|
| `GradScaler(init_scale=…, growth_factor=…, backoff_factor=…, growth_interval=…, enabled=True)` | `GradScaler` 新增 `enabled=True` 参数 |
| `scaler.scale(loss)`（Tensor 或 list/tuple；未启用原样返回） | **`scale` 属性 = `_ScaleFactor(float)`**：既是 float（ORV 既有 `scaler.scale` 读取、`scaler.scale *= …`、`scaler.scale + 1`、`== 8.0`）又可调用：`scaler.scale(loss)` → `scaler._scale_outputs(loss)`。`scale_loss(loss)` 保留为别名 |
| `is_enabled()` / `get_scale()` | 实现；`enabled=False` 时 `get_scale()` 返回 1.0（torch 语义） |
| `get_growth_factor/get_backoff_factor/get_growth_interval` + `set_*` 三个 | 实现 |
| `unscale_(opt)` 接受 optimizer，返回 None；设 found_inf | 同时兼容 ORV 旧签名 `unscale_(params_list)` → 返回 bool（旧测试） |
| `step(opt, *args, **kwargs)`：未显式 unscale 则内部 unscale；found_inf → 跳过 `opt.step()` | 实现；`closure` 报 RuntimeError（同 torch 限制）；返回 True/False（ORV 既有约定；torch 返回 opt.step 返回值） |
| `update(new_scale=None)`：按 found_inf 回退/增长；new_scale 可手动设值 | 实现 `new_scale`（>0 有限校验）；**`update` 不与 ORV 旧语义双计** |
| `state_dict()`：5 键（`scale/growth_factor/backoff_factor/growth_interval/_growth_tracker`）；disabled → `{}` | 输出含这 5 键（+ `_good/skipped/steps` 额外计数）；`enabled=False` → `{}`；`load_state_dict` 接受 old/new 两套 key |

### 双语义兼容（关键设计）

- ORV 旧语义：`step(opt)` 内**自己**做 backoff/growth（旧测试 `test_scaler_skips_step_on_nonfinite` 断言 step 后 `scale==4.0`、`_good==0`）；
  `update()` 是返回 scale 的占位。
- torch 语义：`step(opt)` 只 unscale+跳过，`update()` 才 backoff/growth。
- 兼容办法：`step()` 内照旧 backoff/growth 并置 `_last_step_updated=True`；`update()` 若 `_last_step_updated` 则**只清状态返回当前 scale**（不双计）；
  若从未 step（或手动 unscale_ 后直接 update），`update()` 按 found_inf / `_good>=interval` 处理。
- step 结束时清 `_per_opt/_unscaled`（per-iteration 状态）：自审抓到 —— 不清的话旧测试不调 `update()`，下个 `_Opt` 实例的内存地址可能复用 → 误判为已 unscale 的 found_inf。
- `enabled=False`：`scale(loss)` 原样、`unscale_` 不动、`step(opt)` 直接 `opt.step()`、`update` no-op、`state_dict()=={}`、`get_scale()==1.0`（同 torch）。

## 2. 验证

- **既有测试**（不改它们）：`tests/test_amp_api.py` 14 passed、`test_amp_scaler.py`、`test_amp_bf16.py`、`test_amp_tf32.py` → **31 passed**
  （期间修 3 个自审 bug：① `@property scale` 被同名方法覆盖 → 方法改名 `_scale_outputs`，`_ScaleFactor.__call__` 转发；② `step` 与 `update` 双计 backoff/growth → `_last_step_updated` 标记；③ `_unscaled` 集合不清 + id 复用 → step 后清）。
- **新测试** `tests/test_grad_scaler_torch_api_r118.py` **7 passed**：
  - `scale` 是 float 且可调用：`scaler.scale(loss)` / `scale_loss(loss)` / list 输入 / `scaler.scale*2` / `scaler.scale *= 0.5`
  - `is_enabled/get_*/set_*`
  - `enabled=False` 透传（scale 不变、state_dict=={}、get_scale==1.0、step 直接 opt.step）
  - torch 形状生命周期：bad→跳过 + backoff 一次（update 不双计）→ 2 good steps → 增长
  - `unscale_(opt)` 返回 None + 梯度还原一次（step 不重复 unscale）
  - `update(new_scale=128.0)`；state_dict 含 torch 全部 5 键（与 `torch.amp.GradScaler('cpu').state_dict()` 的键对比）；new_scale=0 拒绝
  - `step(opt, None, 7, lr=0.1)` 透传 args/kwargs
- 本机全量：**1691 passed, 113 skipped, 23 failed**（23 = 同一批 pre-existing；较 R117 的 1684 +7 = 新测试）。

## 3. 边界

- torch 的 `GradScaler` 在 CPU 张量上 `step()` 会断言「No inf checks were recorded」（它的 inf 检查只支持 CUDA）；因此**没有做 torch/ORV 的逐步轨迹对拍**，
  语义按 torch 2.13 源码逐方法核对 + 单测锁住（bad 跳步、单次 backoff、interval 增长、new_scale）。
- ORV 的 `step()` 返回 True/False（不是 torch 的 opt.step 返回值）；`update()` 返回当前 scale（torch 返回 None）。这是既有 ORV 约定。
- `_ScaleFactor` 参与算术后返回普通 float（`+=` 会换成 float，由 setter 接住）；`scaler.scale` 读出来 `type()` 是 `_ScaleFactor`（`isinstance(..., float)` 为 True）。
- 与 CUDA 的 `T.amp()` 关系不变：ORV 默认 AMP 不需要 GradScaler（参数/激活/梯度 fp32，仅 GEMM 输入 cast）；本类用于 PyT 迁移代码与用户自行 fp16 的场景。
