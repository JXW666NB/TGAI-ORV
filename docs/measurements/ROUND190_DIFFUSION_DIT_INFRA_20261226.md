# R190 — 图像生成基建：最小 DiT（AdaLN-Zero 风格 block + ε 训练 + DDIM 采样）6 测通过

接 R189（多模态）。按优先级「多模态 > 图像生成 > 扩散语言模型」补上**图像扩散**的第一块可训骨架。

## 新增 `python/tgai_go/train/diffusion_dit.py`（~250 行）

| 部件 | 说明 |
|---|---|
| `TimestepEmbedder` | t（int 数组）→ `diffusion.sinusoidal_timestep_embedding` → 2 层 MLP → `[B,d]` |
| `DiTBlock` | AdaLN：`ada = Linear(d → 6d)` → `chunk(…, 6, dim=1)` → shift/scale/gate × (attn, mlp)；LN 用 `elementwise_affine=False` 再做调制 |
| `DiT` | patchify → Linear → +pos_embed → depth 个 DiTBlock → 末 adaLN → Linear → `unpatchify` → ε `[B,C,H,W]` |
| `unpatchify` | patchify 的逆（逐元素回原图） |
| `make_diffusion_batch` | q_sample：`x_t = √ᾱ_t·x₀ + √(1−ᾱ_t)·ε`（np；支持指定 timesteps） |
| `ddim_sample` | DDIM eta=0 确定性采样（`NoiseSchedule.ddim_step` 循环，`T.no_grad()`），返回 (x_out, 轨迹) |

## 踩到的 2 个点
1. `T.chunk(t, 6, dim=1)` 的 **dim 必须是能切的那一维**：先 `ada(c)`（c 是 `[B,d]` 2D）再 chunk → 6 个 `[B,d]`；
   直接对 `[B,1,6D]` 在 dim=1 切只得 1 块（ValueError: expected 6, got 1）。
2. 改了 `DiTBlock.forward` 的 c 形状后要让 `DiT.forward` 传 2D `c`（不是 `c.reshape(B,1,d)`）。

## 验证（本地 CPU，`tests/test_diffusion_dit_r190.py` 6 passed + R189 6 测 = **12 passed**）
- `unpatchify(patchify(img)) == img`（atol=0）
- `TimestepEmbedder` 形状 (3,32) 有限
- DiT 前向输出 == 输入形状 (2,1,8,8)；backward 全部参数有 grad 且非全 0
- `make_diffusion_batch` 与公式 oracle 一致（rtol 1e-5）；t∈[0,20)；指定 timesteps 原样
- **固定 batch 可训**：AdamW lr 3e-3，20 步 MSE → 断言末值 < 首值×0.7（实测 loss 3.4→~1.5 量级）
- DDIM：同 seed 完全确定（atol=0）、不同 seed 不同、shape 正确、轨迹长 steps+1

## 下一步
- 图像数据/数据集（npz shard）→ 训练循环 → 采样可视化；AdaLN-Zero 零初始化、CFG；
- .TG/_ckpt 保存该模型的 state_dict；GPU（V100）实测；再往「扩散语言模型」用 masked_diffusion 原语。
