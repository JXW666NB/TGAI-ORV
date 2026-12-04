# 5B 单卡训练（RTX 4090 48GB）实测与配方

测量日期：2026-12-04
硬件：单卡 RTX 4090 48GB（47.40 GiB 可用）、16 vCPU / 54 GiB 主机内存
版本：tgai-orv 1.0.34（源码树实测）

## 结论

**tgai-orv 可以在单张 4090 48GB 上训练 5.0B 模型**（seq512 / batch1 / grad-ckpt /
attn-res block4），峰值 **38.6 GiB**、步时 **1.89 s**（270 tok/s）。

## 配置

```bash
python3 -m tgai_go.train.v3_pretrain \
  --data <data512_v96000> --vocab 96000 --seq 512 \
  --d 1280 --layers 46 --d_ff 5120 --n_q 16 --E 4 --top_k 2 \
  --csa 1 --attn-res --attn-res-block 4 --moe-post-norm --qk-norm \
  --moe-balance sign --batch 1 --grad-ckpt \
  --amp tf32 --opt int8offload
```

- `--amp tf32`：**必须**。`--amp gemm` 会缓存 fp16 权重影子（5B 约 9.4 GiB），
  在 48GB 卡上直接把 5B 推到 OOM（实测 live 44.0 GiB）。
- `--opt int8offload`：优化器 m/v 状态（int8，2.125 B/参数 ≈ 10.0 GiB）常驻
  **pinned 主机内存**，每步按 chunk（默认 256 MiB）流式进出 GPU；
  数值与 `--opt int8gpu --allow-lossy-int8` **逐位一致**（4 步 loss/gnorm 完全相同）。
- 其余配置与 3B 相同（`attn-res` block=4 / 全 global 层 / qk-norm / moe-post-norm）。

## 实测

| 项 | 值 |
|---|---|
| 参数量 | 5,069.9M（d=1280 / 46L / E=4 / d_ff=5120） |
| 峰值显存 | **38.61 GiB** |
| 步时（稳态） | **1.89 s**（270 tok/s） |
| 优化器状态（主机） | 10.03 GiB pinned |
| 权重+梯度（GPU） | 约 37.7 GiB |
| 构建耗时 | 75 s |

对照：3B(53L) 用 GPU 侧 int8 状态为 1.21 s / 35.4 GiB；5B 的额外时间主要来自
计算量 (~2.7× params) 与每步约 21 GB 的 PCIe 往返（pinned 实测 >20 GB/s）。

## 上限与 7B

- 单卡 48GB 的**硬上限约 5.2B**：权重+梯度按 8 B/参数算，5.2B ≈ 41.6 GiB，
  再加激活/上下文 ~5–6 GiB 就到顶。
- **7B 单卡不可行**：仅权重+梯度就 7e9×8 = 56 GB ≈ 52 GiB > 47.4 GiB，
  与优化器/激活无关。7B 必须：① bf16 权重/梯度（每参数 4–6 B）；或
  ② 多卡 ZeRO/EP / CPU offload 训练。

## 复现注意

- `--opt int8offload` 目前**不支持 checkpoint 续训**（与其它非 AdamW 优化器一致，
  CLI 会明确拒绝），只用于显存/吞吐验证或从头训练。
- 主机内存需 > 状态大小（5B ≈ 10 GiB pinned；7B 需 ~14 GiB）。
- 与 `--opt int8gpu` 的数值一致性已在 24L/4 步确定性模式下逐位验证。
