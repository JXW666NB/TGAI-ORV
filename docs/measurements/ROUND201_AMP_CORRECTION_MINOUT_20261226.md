# R201 — 更正：同初值 amp step0 loss 差是 +7.4e-5（不是 +0.027）；minout=1e8 逐位=fp32

## 1. 更正 R196 / R197 / R199 的「同初值 amp loss +0.027」

R196 拿 **amp 的 `loss`（= ce_loss + aux）** 去和 **fp32 的 `ce_loss`** 比了（口径不一致）→ 得出 +0.02706 / "init 敏感 90×"。
正确（全部取 `train_log.jsonl` 的同一字段，V100 同初值 `_r185_pytinit_params`，step0）：

| 字段 | fp32 (R185) | amp gemm (R196) | amp K≤1280 (R199) | amp minout1e8 (R201) |
|---|---:|---:|---:|---:|
| loss | 11.69687853 | 11.69695298 (**+7.44e-5**) | 11.6969955 (+1.17e-4) | 11.69687853 (同 fp32) |
| ce_loss | 11.66988868 | 11.66996322 (**+7.45e-5**) | 11.67000562 (+1.17e-4) | 11.66988868 (同) |
| aux | 0.02698985 | 0.02698975 | 0.02698988 | 0.02698985 (同) |
| gnorm | 0.77589293 | 0.79816120 (**+2.87%**) | 0.76651945 (−1.21%) | 0.77589293 (同) |

- 同初值 amp 的 step0 CE 差 = **+7.45e-5（rel 6.4e-6）**，比 PyT amp16 同初值的 +4.6e-4 还小。
- ⇒ **「amp 偏差强依赖初值 / 放大 90×」作废**（R196/R197/R199 里相关句子已加更正标记）。
- 仍然成立：R195 默认 init 10 步的漂移（AMP−fp32 从 2.97e-4 长到 1.44e-2）；R197 的逐参数梯度表；
  即**问题在反向梯度**（median |r−1| 5.06%、gnorm +2.87%），不在前向 CE。

## 2. `TG_FP16_MIN_OUTPUT=1e8`  sanity（`_r201_orv_amp_minout1e8`，同初值 1 步）

min_output 抬到 1e8 ⇒ 没有任何 GEMM 的 m*n 够阈值 ⇒ 全走 fp32：
`loss 11.696878532568613 / ce_loss 11.66988868107243 / aux 0.026989851496182382 / gnorm 0.7758929261560769`
→ **与 fp32 逐位相同**。⇒ fp16 路径是唯一差异源，其余逻辑无差。

## 3. 修正后的待办
- 反向：① 长 K dW fp16（K≤1280 后 median 5.06→4.02%，ln_f/wq/wkv/ln1 偏差消失）
  ② **res_w_attn / res_gn_attn 仍 ~0.50×（K 无关）** → 下一步用 `TG_FP16_MIN_OUTPUT` 阈值 bisection 找哪类 GEMM 引起。
- 注意：`_r201` 这次 py 请求 client 超时过（通道 429），后来 ping 恢复后查到 run 其实已完成 → 结果有效。

## 证据
- `_r201_orv_amp_minout1e8/train_log.jsonl`、`_r201_gdump_orv_amp_minout1e8/g.rank0.step0`
- `_r185_orv_sameinit/train_log.jsonl`（fp32）、`_r196_orv_sameinit_amp/train_log.jsonl`、`_r199_orv_amp_k1280/train_log.jsonl`
