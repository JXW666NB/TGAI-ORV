# R199 — AMP 归因 2/2：PyT amp16 同初值 grad 几乎= fp32（med 0.06%）；ORV amp 5.06%；`TG_FP16_MAX_K=1280` 只修一部分

> ⚠ **R201 更正**：表中「ORV fp32 / ORV amp step0 loss 11.66988868 / 11.69695298 (+0.0270)」是把 fp32 的 **ce_loss** 与 amp 的 **loss(ce+aux)** 比；
> 正确同字段比：fp32 loss 11.69687853、amp loss 11.69695298 → +7.44e-5（ce_loss +7.45e-5）。『ORV amp +0.0270』作废。其余（grad 比、K1280）有效。

（接 R196/R197。全在 UU 终端 session2 上跑，ntfy 仍 429。）

## 1. PyT amp16 同初值 1 步（seed42 默认初值 = `_r185_pytinit_params` 的来源；`TG_PYT_DUMP_GRADS` → `_r198_gdump_pyt_amp/g.step0`）

| | PyT fp32 | PyT amp16 | ORV fp32 | ORV amp gemm |
|---|---:|---:|---:|---:|
| step0 loss | 11.6701366 | **11.6706**（+4.6e-4） | 11.66988868 | **11.69695298**（+0.0270）|
| step0 gnorm | 0.7766787 | **0.782** | 0.77589293 | **0.798** |
| grad 总比 amp/fp32 | — | **1.0068** | — | **1.0287** |
| median \|r−1\| | — | **0.06%** | — | **5.06%** |

- PyT amp16 的逐参数 grad 与 fp32 **几乎重合**（median 0.06%），只有 attn.gate 1.29 / q_norm 0.91 等小类别略偏；
- ORV amp：median 5.06%、总 +2.9%。`corr(log r_orv, log r_pyt)=0.007`（无相关）。
- ⇒ **PyT amp16 是干净的参照，ORV 的 fp16 GEMM 路径确实引入结构化偏差**（R197 的类别表：ln_f 0.246、L*.wq 0.477、res_*_attn 0.51、csa.gate 0.746、router 1.113 …）。

## 2. 试 `TG_FP16_MAX_K=1280`（把长 K 的 dW GEMM 退回 fp32）：只修一半

同初值 1 步 amp gemm，只加 env `TG_FP16_MAX_K=1280`（`_r199_orv_amp_k1280` / `_r199_gdump_orv_amp_k1280`）：

| | fp32 | amp 默认 (K≤∞) | amp K≤1280 |
|---|---:|---:|---:|
| step0 loss | 11.66988868 | 11.69695298 | 11.6969955 |
| gnorm | 0.77589293 | ~0.798 | **0.76651945** |
| 逐参数范数之和比 | 1 | 1.0287 | **1.0077** |
| median \|r−1\| | — | 5.06% | **4.02%** |
| r<0.9 / r>1.1 | — | 105 / 28 | 53 / 27 |
| 步时 | 90.0s | 70.9s | 81.7s |

- K≤1280 后 **ln_f/wq/wkv/ln1 的大偏差消失**（ln_f 不再在极端表；<0.9 个数 105→53，总比 1.0287→1.0077）→ 这部分确实来自长 K fp16 dW；
- 但 **`L*.res_gn_attn` 0.500、`L*.res_w_attn` 0.501 仍在**（所有层）；csa.gate 1.68、csa.qn 0.923、wo 0.963 等；
- **step0 loss 没变**（11.6969955 vs 11.6969530，都比 fp32 高 0.027）→ 前向差不是长 K GEMM 导致的，是正常前向 fp16 GEMM 在 PyT-init 下的差。
- 代价：步时 70.9→81.7s（+15%）→ 不能靠调 K 默认值来修（且只修一半）。

## 3. 下一步
- 剩余疑点：`res_gn_attn/res_w_attn` 的 grad 正好 ~0.5×（所有层）——像某个 scale 因子 2 的差（比如 fp16 路径某个 gate/·2 被漏或重复）。
  同时 **step0 loss +0.027 是前向的**（PyT amp16 只有 +4.6e-4）→ 值得对 1 步前向逐层对比（对 PyT amp16 同初值 forward 逐层 hidden 差），找第一层出现大差的地方。
- 也考虑：PyT 的 autocast 会把 linear 输出留在 fp16（激活链在 fp16 里），ORV 始终 fp32 再 cast；可能是某处 ORV 的 fp16 输入用法和 PyT 不一致（例如 残差/门控 用了 fp16 输入而 PyT 用 fp32 或反之）。

## 证据（V100）
- `_r198_pyt_amp16_sameinit1/`、`_r198_gdump_pyt_amp/g.step0`（PyT amp16 同初值）
- `_r199_orv_amp_k1280/`、`_r199_gdump_orv_amp_k1280/g.rank0.step0`
- 比较脚本：`_r198_cmp.py` / `_r198_cmp.txt`（PyT vs ORV 表）、`_r199_cmp.py` / `_r199_cmp.txt`（K=1280）
- 本机：`_r52_5090/r198_cmp_pyt_amp.py`
