# R184 — V100 同初值 2 步（ORV vs PyT fp32）：step1 没有复现 5090 的 1.07% gnorm 漂移

> 目标②：先大后小、同初值逐参数归因。本轮把 V100 上的同初值 dump 链路打通并拿到第一批数字。

## 方法（V100，全部实测）

1. **同初值**：`torch.manual_seed(42)` → `M.preset("save_v3_1_5b")` → `TGAIV3Model` → `faithful_parity.map_weights` →
   `set_orv(P0, w)` → **按 CLI.build 顺序重排**（set_orv 按 w 的 key 序重建 → 与 build 的 param_slots 序不同；
   不重排 `load_params` 名字检查会失败）→ `VP.save_params` 得 1091 个 npy（tie 下 emb/head 两个文件同值）。
2. **ORV**：新 env 钩子 `TG_INIT_FROM_PARAMS=<npy dir>`（build 后 `load_params` 覆盖，不恢复 opt/step）；
   `TG_DP_DUMP_GRADS=...\g` + **带名字的 gdump**（R183 的 `param_names_aligned` 修正：tie 去重后 1090 names == 1090 rows，
   已核对 `layers.0.csa.wq` numel=1048576 ✓）。满配置：seq1024 B4×48、amp off、grad_ckpt、ce_chunk512、seed42、stop-at 2。
3. **PyT**：V100 `train_v3.py` 打 `TG_PYT_DUMP_GRADS` 钩子（fp16/fp32 两分支在 unscale 后、clip 前 dump
   `sum(g²)`；备份 `train_v3.py.bak_r185_pytdump`），同 seed42、amp fp32、max-steps 2。

## 结果（V100 同初值，2 步）

| | ORV | PyT | 相对差 |
|---|---:|---:|---:|
| step0 CE | 11.66988868 | 11.6701366 | **−2.1e-5** |
| step0 gnorm | 0.77589293 | 0.7766787 | **−9.5e-4** |
| step1 CE | 11.67090651 | 11.6706075 | **+2.6e-5** |
| step1 gnorm | 0.80874397 | 0.8089537 | **−1.3e-5** |

- **V100 上 step1 没有出现 5090 的 gnorm +1.07% 漂移**（这里是 −1.3e-5，几乎打平；5090 的 loss rel 1.3e-4 这里 CE 2.6e-5）。
  5090 的 step1 漂移更像是 **5090-specific 的浮点归约/算法顺序噪声**（不同 cuBLAS/CUDA 路径），非语义 bug。
- 逐类别（gnorm 比 ORV/PyT，结构映射 1090/1090 全覆盖；1084 有梯度）：
  - step0 已有 ±1% 级：k_norm 1.0187、q_norm 1.0079、latent_norm 0.9917、conv 0.9966、gate 0.818（微小 g）、其余≈1。
  - step1 全部 ≤±1.4%：conv 0.990、k_norm 0.986、latent_norm 0.9866、ln2 0.9964、mlp_res 0.9962、router 0.9969、
    w1/w2 1.0003、shared 0.9998、embed 1.0002。
  - 逐参数 median |r0−1| 3.5e-4 → median |r1−1| 1.19e-3；step1 绝对差最大的是 q_norm/k_norm/gate 这类 g1~1e-5 的
    微小梯度参数（符号翻转级噪声），不构成语义问题。
- ⚠ 口径保留：V100 step0 的 aggregate gnorm 差（0.095%）比 5090 的 0.028% 大 3.4×；**V100 全量 1328 分片下
  ORV/PyT 数据顺序是否逐元素一致尚未复核**（R52 只验过 5090 的 2 分片子集）→ step0 CE 的 2e-5 差可能含数据顺序因素，
  下一步先核对第一 batch ids。若数据顺序一致，则说明 V100 上 step0 的浮点差就到此为止、并不放大。

## 代码改动（已提交）

- `v3_pretrain.py`: `param_names_aligned(P, params)`（tie 去重 1090 vs param_names 1091 的修复）；`TG_INIT_FROM_PARAMS` env 钩子。
- V100 本地：`train_v3.py` 加 `TG_PYT_DUMP_GRADS`（`.bak_r185_pytdump`）。
- 排坑：① `FP.set_orv` 重建的 P 键序 ≠ build 序 → `reorder_like(build_P, set_orv_P)` 后才可 save/load；
  ② `save_params` 不清理目录 → 残留旧文件导致 load 数量 2131≠1091 → 保存前 rmtree；
  ③ 早期 gdump names 1091 vs rows 1090（tie）→ 已修。

## 证据（V100）
- `D:\orv_r133\_r185_gdump_orv\{g.rank0.step0,g.rank0.step1}`（带 names，1090）
- `D:\orv_r133\_r185_gdump_pyt\{g.step0,g.step1}`（1090）
- `D:\orv_r133\_r185_pytinit_params\`（1091 npy）、`_r185_orv_sameinit\`、`_r185_pyt_sameinit\`
- 本机：`_r52_5090/r185_cmp_small.py`（比较脚本，V100 上运行过）


## 补：V100 全量 1328 分片的数据顺序已验证一致（本轮）

`PackedCorpus(paths, seq=1024, seed=42).take(4)` vs PyT `PackedDataset(D, seed=42).order(0)[:4]` → `get_batch`：
**ids 4096/4096 全等、labels 全等、seg 全等（0 mismatch）**（`r186_data_order_check.py`，V100 实跑 34.5s）。
→ 上面的 step0 2e-5 CE 差**不是**数据顺序造成的，而是 V100 上浮点路径（cuBLAS/归约顺序）差；且它没有放大（step1 gnorm −1.3e-5）。
- 注：`expand_data_paths(specs)` 吃的是 **list**（传字符串会被按字符拆开 → 去 glob 出 system32 的 .bin → 报 `--bin-dtype` 错），脚本里要写 `[D]`。
