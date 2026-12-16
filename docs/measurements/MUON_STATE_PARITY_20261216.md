# Muon + AdamW 混合优化器、参数路由与非 AdamW 状态存档/续训（2026-12-16，V100）

> **更新（2026-12-16 第 13 轮）**：本文件写于 fp16 Newton-Schulz / fp16 动量语义/
> LR warmup 对齐之前（其中“ns_dtype 只实现 fp32、fp16 明确报错”已过时）。最新实现与
> 对拍见 `docs/measurements/MUON_FP16_LR_20261216.md`：支持 `--ns-dtype fp16`、
> fp16 动量 half 域逐位对齐、`CosineDecayLR` 对齐 PyTorch `cosine_schedule`。

## 实现

### 1) 通用 ORV 能力
- `python/tgai_go/train/__init__.py::Muon`
  - 新增 `adjust_mode`：`original`（默认，旧行为）/ `match_rms_adamw`
    （`0.2*sqrt(max(n,m))`，PyTorch `optim_v3` 默认）/ `none`；CPU 与 CUDA 路径同步。
  - 新增 `ns_dtype`：目前只实现 `fp32`；传 `fp16/bf16` **明确抛 NotImplementedError**
    （不静默用 fp32 冒充；fp16 Newton-Schulz 训练内核待后续实现）。
- 新模块 `python/tgai_go/train/optim_muon.py`
  - `split_params_for_muon(named_params)`：对齐 PyTorch `optim_v3.split_params_for_muon`
    的名称+形状规则（2D、`min(shape)>1`、`name.endswith("weight")`、
    排除名称含 `embed/lm_head/norm/ln1/ln2/conv`）；额外把名称含 `conv` 的参数强制给
    AdamW —— ORV 把 conv 权重存成 2D `(latent,k)`，而 PyTorch Conv1d 是 3D `(latent,1,k)`，
    这条规则让两边的**路由结果**一致。
  - `MixedMuonAdamW`：组合 ORV `Muon`（muon 组）+ ORV `AdamW`（adamw 组）；
    两套 base lr（`lr_muon`/`lr_adamw`），写 `opt.lr` 时按比例同时更新两者
    （对齐 PyTorch `Trainer.set_lr`：`lr * (base / args.lr)`）；暴露 `.params`、
    `zero_grad()`、`step()`、`state_bytes()`、`t`。
  - `named_params_from_tree`：通用参数树展平工具。

### 2) V3 训练器接线（`v3_pretrain.py`）
- `--opt muon` 改为 PyTorch 生产语义的 **Muon + AdamW 混合**（不再是把 2D 权重
  全部（含 embedding/head）交给 Muon 的旧行为；**旧 Muon checkpoint 不兼容**）：
  - `_named_params_pyt(P)` 把 ORV 参数树映射成 PyTorch 风格名字（tie 按 id 去重，
    `head` 并入 `embed.weight`），并断言路由集合 == `CLI.params_of(P)`、无重复；
  - Muon 组/AdamW 组张量数、参数量与 PyTorch 模型实测完全一致（见下）。
- 新/改 CLI 参数与别名：
  `--lr-muon`(=`--muon-lr`, 默认 0.02)、`--momentum`(=`--muon-momentum`, 默认 0.95)、
  `--muon-adjust`(默认 `match_rms_adamw`)、`--ns-steps`(默认 5)、
  `--ns-dtype`(默认 fp32；fp16 明确报错)、`--muon-state-dtype`(fp32/fp16，覆盖
  `--muon-fp16/--muon-fp32-mom`)、`--muon-beta1`(0.9)/`--muon-beta2`(0.95，
  对齐 PyTorch `build_optimizers` 的 AdamW 组默认 betas)。
- 状态存档/续训：
  - `MixedMuonAdamW`：`opt/muon/` 保存动量缓冲**保留原 dtype**
    （fp16 存 uint16 位模式原样，fp32 存 fp32）+ `t` + `is2d/meta.json`；
    `opt/adamw/` 用 **fp32 m/v**（精确续训；AdamW 组只有 embed/head/norm/conv 等，
    体积可控）+ `t.txt`；`opt/meta.json` 记录 kind/t；
  - 单独 ORV `Muon` 与 `Adafactor` 也支持（Adafactor 保存 row/col/sq/mom 缓冲
    + 每参数 `_t`）；`fp16mom` 原有路径保留；`int8*` 仍明确拒绝续训；
  - `train_state.json` 增加 `opt`（优化器种类）与 `opt_meta`
    （`muon_adjust/ns_steps/ns_dtype/state_dtype/betas`），续训时不一致明确报错；
    `RESULT`/`result.json` 增加 `opt`、`opt_meta`。

## V100 对拍（`lab/rent/parity_remote/muon_parity.py`）

### A) 参数路由 vs PyTorch `optim_v3.split_params_for_muon`
小模型 d128/L2/n_q4/E2/csa2/faithful（tie/post_norm/qk_norm/AttnRes block2/quantile）：

| | Muon 张量 | Muon 参数 | AdamW 张量 | AdamW 参数 |
|---|---|---|---|---|
| ORV | 29 | 700,928 | 23 | 133,249 |
| PyTorch | 29 | 700,928 | 23 | 133,249 |

Muon 组形状多重集完全相等；AdamW 组形状多重集不同仅来自**表示差异**：
ORV `conv (latent,k)` vs PyTorch `(latent,1,k)`（导出时已翻转方向）、
ORV AttnRes proj `(d,)` vs PyTorch `(1,d)`；参数总量与路由完全一致。
`tie_preserved=True`。

### B) 两步优化器数值对拍（fp32 NS / state；adjust=match_rms_adamw；lr_muon=0.042, lr=5.2e-4, betas=(0.9,0.95)）
每步 ORV/PyTorch 各自 forward→backward→clip(1.0)→step→update_moe_bias：

| 指标 | step0 | step1 |
|---|---|---|
| loss ORV / PyT | 6.95280266 / 6.95280168 | 6.96389341 / 6.96389360 |
| loss 相对差 | 1.40e-7 | 2.66e-8 |
| gnorm ORV / PyT | 5.76667788 / 5.76667738 | 5.23501465 / 5.23501444 |
| gnorm 相对差 | 8.75e-8 | 3.96e-8 |

两步后全部 **52** 个参数逐一对比（无缺失映射；conv 按翻转/AttnRes 按展平对齐）：

- 除 `embed.weight` 外，51 个参数的 `max_abs / ref_max` **≤ 8.84e-6**；
- `embed.weight`：max_abs **8.20e-6**（ref_max 0.0940 → 8.76e-5）；
  根因定位：embedding 反向累加顺序差异（ORV atomicAdd vs PyTorch scatter）导致
  m 状态差 max_abs 3.63e-8（v 差 1.01e-9）；AdamW 的归一化更新在**小梯度行**上把
  该差值放大（与 weight decay 无关：单步诊断中 wd=0.1 与 wd=0.0 的 embed 差同为
  3.27e-6；同一诊断中 `ln1` 差为 0.0）。
- 状态缓冲：
  - Muon 动量：max_abs 2.74e-7 / max_ref 0.0410（相对 6.69e-6，worst=CSA kv_down）；
  - AdamW m/v：max_abs 3.63e-8 / max_ref 0.00397（相对 9.15e-6，worst=embed.m）。
- 其余误差来源：ORV Muon 权重衰减 `p - (lr*wd)*p` vs PyTorch `p*(1-lr*wd)` 的 1 ulp
  量级差异；Newton-Schulz 范数归约顺序 // 快路径并行求和 vs PyTorch cuBLAS；
  ORV AdamW 内核与 torch AdamW 的 elementwise 舍入顺序。

### C) CLI checkpoint/续训精确性
小模型（d64/L2/nq4/E2/csa2，seq64，4 步；不中断 vs 2 步中断+续训；同 seed/数据）：

| 优化器 | 不中断 losses | 续训 losses（前2 + 后2） | 最终参数 max_abs | 两次不中断基线 max_abs |
|---|---|---|---|---|
| muon（state=fp16, 生产式） | 6.25447655, 6.22880173, 6.22623014, 6.24158525 | 完全相同（见下） | **2.33e-10** | 2.33e-10 |
| muon（state=fp32） | 完全一致 | 完全一致 | 1.19e-7（1 ulp @ ln1≈1.0） | 5.82e-11 |
| adafactor | 完全一致（前 3 步）；末步差 4.8e-7（打印 8 位） | 同上 | 5.96e-8 | 5.96e-8 |

（muon fp16 完整 losses：不中断/续训均为 [6.25447655, 6.22880173, 6.22623014, 6.24158525]；
续训与不中断 4 步 loss 完全相同。muon fp32 完整 losses 均为
[6.25447655, 6.22880173, 6.22623539, 6.24155188]。）

⇒ `muon`（fp16 动量状态）与 `adafactor` 的状态恢复与不中断运行差异 ≤ GPU 运行间
非确定性基线；loss 全 4 步一致。`muon` fp32 的参数末位 1 ulp 差出现在 `ln1≈1.0`
（loss 4 步完全相同），属于 fp32 累加顺序末位噪声量级。

## CPU 单测

`tests/test_optim_muon.py`：PyTorch 同款路由规则（含 conv/embed/head/norm/非 weight/
singleton 形状）、Muon adjust_mode 缩放、ns_dtype=fp16 明确报错、CLI 别名解析、
Mixed `.lr` 比例缩放、`--ns-dtype fp16` 在加载数据前报错、tiny V3 参数树全覆盖且
无重复、MixedMuonAdamW(fp32) 与 Adafactor 状态保存/加载**逐位一致**。

加既有选测共 **64 passed**（本次 CPU 运行）。

## 仍未完成 / 生产配方剩余差距（诚实列出）

1. **ORV Muon `ns_dtype=fp16` 未实现**：PyTorch 生产 `--ns-dtype fp16` 用 fp16
   Newton-Schulz 迭代；ORV 目前明确报错。本轮优化器数值对拍在 fp32 NS/state 下完成。
2. **Muon fp16 动量更新语义未与 PyTorch `--muon-state-dtype fp16` 对拍**：
   保存/续训保留 uint16 位模式已验证；但 ORV 动量内核把 fp16 buffer 放大到 fp32 更新
   再转回 fp16，PyTorch 在 fp16 内 `mul_`/`add_`，两者舍入不同；生产配方需再对拍/修正。
3. **PyTorch 生产 `--amp fp16`（autocast + GradScaler）与 ORV AMP 语义不同**：
   ORV AMP 只 cast GEMM 输入（参数/激活/梯度保持 fp32，无 GradScaler），且不支持
   fp16 激活存储；仅作 fp32 数学等价或以 ORV `amp=gemm/mlp` 近似会有差异，需要实测
   决策/实现。
4. **LR warmup 公式差 1 步**：ORV `CosineLR(warmup_start=0)` 第 0 步 lr=0、之后
   `n/warmup`；PyTorch `cosine_schedule` 用 `(step+1)/warmup`（第 0 步=base/warmup）。
   过 warmup 后 ORV `T_max=steps-warmup` 与 PyTorch 分母 total-warmup 公式一致。
   生产 warmup=2000，需在进入 1.5B 全配置对拍前对齐。
5. 1.5B/16 专家/seq1024 的显存/速度与完整生产配置多步 ORV↔PyTorch 对拍仍未做。
