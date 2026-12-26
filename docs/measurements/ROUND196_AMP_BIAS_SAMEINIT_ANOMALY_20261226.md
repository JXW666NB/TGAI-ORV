# R196 — AMP 偏差定位（1/N）：同初值（PyT init）下 amp gemm 的 step0 loss 差 +0.027（是默认 init 的 90×）

> ⚠ **R201 更正**：本文件里「同初值 amp step0 loss +0.02706 vs fp32」是把 amp 的 loss(=ce+aux) 与 fp32 的 ce_loss 比出来的**错口径**。
> 正确：amp loss 11.69695298 vs fp32 loss 11.69687853 → **+7.44e-5**；ce_loss +7.45e-5。『初值敏感 90×』作废。详见 ROUND201_AMP_CORRECTION_MINOUT_20261226.md。

> 接 R195：10 步里 ORV amp gemm 的 loss 累计落后 fp32 到 1.24e-3；PyT amp16 不漂。
> 本轮做「同初值 1 步 gdump 逐参数比」——第一步先用 `TG_INIT_FROM_PARAMS`（PyT seed42 init）跑 ORV amp gemm 1 步。

## 结果（V100，同初值 `_r185_pytinit_params`，满配置，amp gemm，stop-at 1）

| | ORV fp32（R185） | ORV **amp gemm**（R196） | 差 |
|---|---:|---:|---:|
| step0 loss | 11.66988868 | **11.69695298** | **+0.02706 (= +2.32e-3 rel)** |
| step0 gnorm | 0.77589293 | **0.798**（log 3 位） | **≈+0.022 (+2.8%)** |
| 步时 | 90.0s | 70.88s | |

- 日志确认：`[init] TG_INIT_FROM_PARAMS -> loaded 1091 params`、`[amp] 已登记 1090 个参数地址给 fp16 影子缓存`、
  `state={'fp16': True, 'c32': True, 'cache': {'entries': 0, ...}}`（start 时缓存为空 → 不是 stale 影子）。
- **对比默认 init 的同一对比**：amp − fp32 = +2.97e-4（rel 2.54e-5），gnorm 0.827 vs 0.820。
  → 同初值（PyT init）下 amp 的偏差被放大 **~90×**（loss），gnorm 差也大。
- ⇒ **AMP 的偏差强烈依赖初值**。这不是「普通的 fp16 舍入噪声」该有的样子。
  候选：PyT init 的某些权重尺度/分布让 fp16 路径的误差被放大（溢出？大激活？）；
  或 amp 路径上某个 op 只在特定尺度下暴露问题（如 cast 的 round-to-nearest 假设、cuBLAS 算法选择）。
- 待做：读 `_r196_gdump_orv_amp/g.rank0.step0` 与 `_r185_gdump_orv/g.rank0.step0`（同初值 fp32）逐参数比
  → 看哪些参数/类别的 grad 先偏；同时对比两种 init 的参数统计（尺度差在哪）。

## ⚠ 本轮遇到的环境问题：V100 `D:` 盘满了
- `wmic logicaldisk`：C: free 36.5 GB / 128.9 GB；**D: free 2.6 MB / 870.9 GB**（几乎全满）。
- 影响：① PyT 10 步 run 结尾 `torch.save` 的 `unexpected pos ...` 就是这个（写不进去）；
  ② 之后 V100 ops 通道变得很不稳定：ping 有时通（20:25:15、20:32:45），但 `py` 请求在 20:12 之后全部超时
  （`%TEMP%` 在 C:，不是 temp 写不进；具体原因待查——也可能是 D: 满导致 agent 写日志失败/其它）；
  `exec` 的小输出命令仍能通；多 chunk（>2200 字符）的响应经常只到 seq0 → 客户端 TIMEOUT。
- 下一步（通道恢复后）：先清 V100 的旧 `_r1xx` 输出目录（腾 D: 空间），再跑 gdump 对比脚本。
- 需要用户协助的：如果 V100 已休眠/agent 失联，请帮忙看一眼；或同意我清理旧的 `_r1xx` run 输出（大多是本次会话产生的、可重跑）。

## 证据（V100）
- `_r196_orv_sameinit_amp/run.log`、`_r196_gdump_orv_amp/g.rank0.step0`（1090 条，含 names）
- 对照：`_r185_gdump_orv/g.rank0.step0`（同初值 fp32）、`_r185_gdump_pyt/g.step0`（PyT fp32）
- 初值：`_r185_pytinit_params/`（1091 个 npy）
