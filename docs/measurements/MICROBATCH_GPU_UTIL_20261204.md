# micro-batch 与 GPU 利用率实测（RTX 4090 48GB，2026-12-04）

问题：seq512/batch1 时 ORV 与 PyT 的 GPU 利用率都只有 ~44%，如何"不让 GPU 空转"。
方法：`nvidia-smi dmon` 每秒采样 SM 利用率；`TG_LAUNCH_STATS=1` 统计每步 kernel 发射；
`TG_LAUNCH_TRACE=1` 按 Python 调用栈归因；吞吐用 `6·P·tokens/step_time` 折算 TFLOPS。

## 1. 每步 kernel 发射与归因（1.71B / 24L）

| batch | 每步 kernel 数 |
|---:|---:|
| 1 | **6,833** |
| 2 | 12,819 |
| 4/8 | 12,819 |

调用点归因（2 步合计 13,666 次，`<-` 表示调用栈）：

| 次数 | 调用点 | 说明 |
|---:|---|---|
| 1,348 | `add_ <- _acc <- bw` | **梯度累加：每个参数张量一次发射**（约 674/步）|
| 1,108 | `mul_bcast <- bw` | AttnRes 残差反向的广播乘 |
| 668 | `cat_place <- _cat_cuda <- cat <- block_attn_res_cat` | AttnRes 每层两次拼 block |
| 526 | `cat_extract <- bw` | cat 的反向切片 |
| 424 | `scale <- bw` | 反向缩放 |
| 384 | `transpose2d/permute <- _matmul_cuda` | GEMM 前 materialize 转置 |
| 384 | `mul_bcast <- __mul__ <- v3_rope` | RoPE |
| 384×3 | `index_gather / situ_glu / cat_place <- moe_dispatch_orv` | **MoE 每专家 3 次发射** |
| 328×3 | `mul / pow_scalar / sum_axis <- block_attn_res_cat` | AttnRes 打分算子 |

**结论**：6.8k 次发射 ≈ 20–30 ms（按 3–4 µs/次估），占 b1 步时（414 ms）**<7%**；
发射不是主瓶颈，GPU 空转的主因是**每步工作量太小**（512 token）。

## 2. micro-batch 放大 = 提高利用率最直接的手段

### 1.71B（24L）

| batch | 步时 | 吞吐 | TFLOPS | 峰值显存 |
|---:|---:|---:|---:|---:|
| 1 | 0.414 s | 1,237 tok/s | 5.1 | 19.01 GiB |
| 2 | 0.646 s | 1,586 tok/s | 6.5 | 19.34 GiB |
| 4 | 0.886 s | 2,312 tok/s | 9.5 | 20.14 GiB |
| 8 | 1.453 s | **2,818 tok/s** | **11.6** | 22.02 GiB |

### 3.32B（48L）

| batch | 步时 | 吞吐 | TFLOPS | 峰值显存 | fwd / bwd |
|---:|---:|---:|---:|---:|---|
| 1 | 1.046 s | 490 tok/s | 10.0 | 35.74 GiB | 0.558 / 0.397 s |
| 2 | 2.021 s | 507 tok/s | 10.4 | 36.22 GiB | 1.048 / 0.882 s |
| 4 | 2.711 s | 755 tok/s | 15.5 | 37.29 GiB | 1.646 / 0.971 s |
| **8** | **4.31 s** | **950 tok/s** | **19.4** | **39.75 GiB** | 2.86 / 1.35 s |
| 16 | 12.29 s | 667 tok/s | 13.4 | 44.65 GiB | **8.98** / 3.19 s |

- **b1→b8：吞吐 1.93×、TFLOPS 10.0→19.4（≈2×），显存只 +4.0 GiB**。
- b16 断崖（fwd 2.86→8.98 s，3.1×）**与分配器无关**：
  `TG_POOL_GB=45 TG_ALLOC_GUARD_GIB=2` 放宽后仍 12.66 s（44.65 GiB 不变）⇒ 是内核/调度在
  更大 batch 下的效率问题，不是池抖动。
- b8 两次复测一致（4.337/4.311 s，944/950 tok/s），可信；此前"b8 回落"是采样干扰造成的误判。

## 3. 建议（不写死路径，只给容量规则）

1. **micro-batch 取「峰值 ≤ ~40 GiB」的最大值**：3.3B → b8（39.75 GiB）；
   1.7B → b8 甚至更大（22 GiB，余量充足）；5.07B（38.6 GiB @b1）先把 batch 维持在 1–2。
2. **不要让峰值逼近 44 GiB**：b16 到 44.65 GiB 时前向慢 3.1×，且不是分配器能救的。
3. 若还要更高利用率：按归因清单做**通用融合**（按收益排序）：
   ① 梯度累加批量化（674 发/步）② MoE dispatch 三连（576 发/步）
   ③ AttnRes cat/切片（~600 发/步）④ RoPE 融合（192 发/步）⑤ GEMM 转置融合（384 发/步）。
   每项都与模型尺寸无关，是"每参数成本"的通用下降。
4. CUDA Graph 不再考虑：`docs/CUDA_GRAPH_FINDINGS.md` 已实测判定（arena 只增不减，
   1.5B 需 28 GiB），与这里的结论一致。

## 4. 与 PyT 的对照（同尺寸最优配置）

| 配置 | 吞吐 | 峰值显存 |
|---|---:|---:|
| ORV 3.32B b1（默认） | 490 tok/s | 35.74 GiB |
| ORV 3.32B **b8** | **950 tok/s** | 39.75 GiB |
| PyT 3.32B b1（bnb8bit） | ~520 tok/s | 35.58 GiB |

⇒ 大尺寸下 ORV 通过 micro-batch 把吞吐从与 PyT 持平提升到 **~1.8×**，显存多 4.2 GiB（仍在单卡内）。
PyT 侧当前 harness 不支持 `--batch`，同 batch 对拍待补（下一步）。
