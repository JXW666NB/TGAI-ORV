# Round 50：Round40 基线之后全部代码 diff 自审

范围：`git diff a0e319e..HEAD -- python tests lab`（提交 cfb9d8c/9537bb9/ad708af/d2791c5/a126989 等）。
仅 3 个源文件 + 4 个测试/脚本被改；其余均为 docs / 实测证据。

## 1. `python/tgai_go/train/cuda.py`（1 行）
```cpp
float dxn = (n > 0.0f) ? __fmul_rn(gn, __fdiv_rn(r[i], n)) : 0.0f;
```
- 只改 `rmsnorm_vecnorm_bwd_dx`（vector_norm 路径）；n>0 分支与旧表达式**完全一致**（保持 bitwise）；
  n==0 时 `gn=gnn*2n=0`、`x=0`，第二项数学上为 0；防 `0/0`。
- 零行来源：pad_id=256 嵌入行=0（真实 packed 数据 pad token）。回归 `test_rmsnorm_zero_row.py`
  [5,64]/[4,256]/[2,3,128] 3 passed；vecnorm=0 旧路径无此问题；非零行 unperturbed。
- 风险：若 x 极小非零（n>0 但 subnormal）仍走原式不改变语义；不改前向。

## 2. `python/tgai_go/train/v3_pretrain.py`（+30/-4）
- 新增 `_explicit_cli_dests(parser, argv)`：仅识别 `option_strings` 精确匹配的长选项（支持
  `--opt=val`），负数值 (`-1`) 不在 option map，不会被误当选项。未支持 argparse 前缀缩写
  （`--z-lo`）——ORV 文档/脚本均用全名，可接受。
- `apply_preset(a, name, explicit=None)`：默认 None 与旧行为完全一致（parity 脚本的
  `apply_preset(a, "save_v3_1_5b")` 不受影响）；显式 CLI dest 跳过 preset 覆盖。
- `main(argv=None)`：若 None 用局部 `import sys as _sys` 取 argv（v3_pretrain 模块原本未 import sys；
  首次上传后运行暴露 NameError，已修，V100 实跑 aux_off RC=0 验证此路径）；else 复制传入 list。
- 影响审计：`CLI_PRECEDENCE_AUDIT_ROUND49_20261221.md`（bench 只多出 max_seq 2048→1024，仅校验；
  qk_telemetry_every 相同 ⇒ R43/R44/R48 数值路径不变）。
- 测试：`test_preset_cli_override.py` 2 passed（本机 + V100）；`test_v3_pretrain.py` 25 passed；
  本机全量 1303 passed/72 skipped/23 既有环境失败。

## 3. 测试/脚本
- `tests/test_rmsnorm_zero_row.py`（GPU）、`tests/test_preset_cli_override.py`（CPU）、
  `tests/test_ce_reduction_cpu.py`（R42 已有）；`lab/rent/parity_remote/ablate_b4acc1_r48.py`、
  `diag_variant_r43.py`、`diag_variant_r43.py` 为诊断脚本（--no-final-save、只读语料，不碰生产）。
- 无其它运行时代码改动；`git status` 干净；旧 R17 代码只在 `D:\orv_work\orv_r17` 临时对照，未入产线。

## 4. 结论
- 代码改动范围小、可回退（V100 备份 `cuda.py.bak_r43_zero_rmsnorm`、`v3_pretrain.py.bak_r49_cli_override`）；
- 未发现新引入的未处理风险；推理已恢复运行（4 端口 UP，GPU ~22.9GB used），本轮未再占卡。
