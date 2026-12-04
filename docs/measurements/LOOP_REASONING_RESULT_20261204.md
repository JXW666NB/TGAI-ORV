# 循环推理（LoopCD/早退对比）在 TGAI NB V2.7 上的实测结论

日期：2026-12-04　机器：V100-32GB　模型：`TGAI_NB_V2.7.tg`（L=28, D=1024, NH=16, FF=4096, V=32779, experts=2/8）
后端：ORV（仓库 1.0.35 的 `V27Trainer.forward_all`，fp32，峰值 11.20 GiB，装载 79.1 s）

## 实验设置（实验 1：免训练）

- 数据：`D:\预训练语料库\00_原始\zh_FineWebEduChinese\zh_fwe_v21_34-part-00005.jsonl`
  前 200 条 `{"text"}` 抽样，前 20 条评测（teacher-forcing 答案区 NLL）
- 基线：正常末层 logits 的 NLL
- 处理臂：早退层隐藏态 `h_k` 按 LoopCD 公式与末层融合
  `pushed = mf + ω(mf - ref)`，`out = pushed·rms(mf)/rms(pushed)`，ω=0.3，k∈{16,20,24}
- 统计：配对 bootstrap 95% CI（1000 次）
- **零改动校验**：ω=0 时隐藏态/logits 与基线逐位相同（max|Δ|=0）⇒ harness 可信

## 结果

| 臂 | NLL | PPL | ΔNLL% (95% CI) | win% |
|---|---:|---:|---:|---:|
| A baseline | **2.5967** | **13.42** | — | — |
| C@16 ω=0.3 | 3.0774 | 21.70 | **+18.51%** [+16.58, +20.69] | 0% |
| C@20 ω=0.3 | 2.7768 | 16.07 | **+6.94%** [+5.87, +7.94] | 0% |
| C@24 ω=0.3 | 2.6153 | 13.67 | **+0.72%** [+0.47, +0.98] | 10% |

## 结论

1. **免训练的 LoopCD/早退对比在 V2.7 上全部变差**（越早退越差，符合"模型未按循环训练"的预期）。
2. 视频仓库（jasontitus/dsv41-loop-eval）自证：**零 adapter 时 depth=2 与 depth=1 逐位相同**，
   所以"免训练循环"本身是空操作；其收益来自 **35.4M 参数的 loop adapter + loop-aware 训练**。
3. 若要在 V2.7 上尝试，唯一有意义的下一步是**训练小 loop adapter**（基座冻结、单卡 V100 可行），
   且需要独立 QA 集判定，不能只看 NLL。

## 复现

```bash
# V100，repo/python + lab/loop_reasoning
python eval_nll.py --model D:\tgai_gguf\TGAI_NB_V2.7.tg --data eval_sample.jsonl \
  --preset raw --limit 20 --seq-len 512 --device cuda
python exp_earlyexit.py --model D:\tgai_gguf\TGAI_NB_V2.7.tg --data eval_sample.jsonl \
  --preset raw --limit 20 --seq-len 512 --device cuda --check-identity --layers auto
```

## 局限（必须声明）

- 数据来自预训练语料（可能与 V2.7 训练集重叠）；NLL 只是语言建模指标，不等于"变聪明"。
- 20 条样本、单一 ω=0.3；更多样本/ω 网格可能改变幅度，但方向（全为正）在 95% CI 下已显著。
- 未测"训练 adapter"臂。
