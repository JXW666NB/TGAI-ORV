# Hetero RoPE / partial rotary / MQA / CSA local window / SWA / V3 1.5B 预设（2026-12-16，V100）

## 实现

- **通用 RoPE**（`v3_ops.py`）：
  - `rope_rot_dim(d_k, partial)`：与 PyT `RotaryPositionEmbedding` 同规则
    （`round(d*partial)` 取偶、裁剪 `[2,d]`）；
  - `rope_rot_dim_cfg(cfg, d_k, is_global)`：hetero 时 global/local 各取
    `partial_rotary_global/local`，否则取 `rope_partial`（默认 1.0）；
  - `v3_rope_partial(x, cos, sin, rot_dim)`：只旋转最后一维前 `rot_dim` 维、其余直通
    （与 PyT partial 分支一致）；`attention_orv` / `_attention_qk_norm` 均支持 `rot_dim < d_k`
    （非融合 RoPE 路径），`v3_csa._rope` 原本已支持 partial。
- **滑窗（SWA）**：`_causal_mask_np(lq, lk, window)` 与 `attention_head_max(..., window=)`
  按 PyT 的 `kj >= qi - sw + 1` 生成因果+滑窗掩码；`attention_orv` 与 `_attention_qk_norm`
  新增 `sliding_window` 参数（与 seg 掩码相加合成；SDPA 显式掩码路径，flash/lowmem 下拒绝）。
  `v3_masks` 原有 `causal_additive/seg_additive(sliding_window=)` 与之一致。
- **MQA / CSA**：`v3_train_cli.build` 创建 `CSAConfig` 时传入
  `n_kv_heads=cfg["n_kv_attn"]`（0→n_q；1=MQA）、`rope_theta`、`rope_partial`、`max_seq_len`；
  Global 层权重 `wk/wv` 行数按 `n_kv_attn*d_k`；QK-Clip entries 由实际权重形状推导 n_kv。
- **训练器**（`v3_pretrain.py`）：
  - 新参数：`--n-kv-heads --csa-compress --csa-latent --csa-local-window --sliding-window
    --rope-theta --hetero-rope --rope-theta-global --rope-theta-local
    --partial-rotary-global --partial-rotary-local --max-seq --preset`；
  - `_expand_cfg` 保持旧默认路径 cfg **逐字不变**（新键只在显式传参/preset 时写入；旧 checkpoint 续训不受影响）；
  - `make_rope_tables(cfg, seq)` 返回 `{"local": (cos,sin), "global": (cos,sin)}`；
    `forward_loss` 支持单表（旧调用）或字典：CSA 层用 local 表，Global 层用 global 表，
    Global 层 `rot_dim = rope_rot_dim_cfg(cfg, d_k, is_global=True)`；
  - `--preset save_v3_1_5b` = PyT `preset('save_v3_1_5b')` 全部架构字段：
    d=1024,L=16,n_q=16,d_ff=1664,vocab=96000,E=16,top_k=2,shared=1,MQA `n_kv_heads=1`,
    csa=4(每 4 层 1 Global)/compress=4/latent=256/local_window=128,
    sliding_window=128, hetero_rope=True（local θ=10000/full，global θ=160000/partial=0.25）,
    attn_res_block=2, tie/post_norm/qk_norm, quantile, z/aux=1e-4, bias_lr=1e-3,
    qk_clip_tau=100/alpha=0.5/telemetry_every=4, pad_id=256, max_seq=2048
    （数据/优化器/lr/步数仍由 CLI 指定）。

## V100 对拍（`lab/rent/parity_remote/hetero_mqa_parity.py`）

### 1) 预设字段
`save_v3_1_5b` 与 PyTorch `model_v3.preset('save_v3_1_5b')` 逐字段比对：
**除 `qk_telemetry_every` 外全部一致**。唯一差异是有意的：PyT `preset()` dataclass 该字段默认 1，
生产启动命令 `_run_prod.bat` 显式传 `--qk-telemetry-every 4`；ORV `--preset` 对齐**生产配方**（4）。
（d_k=64；global rot_dim=16；local rot_dim=64。）

### 2) 中尺寸全特性模型（3 CSA + 1 Global，B=2，seq=128）
配置：d512/nq8/MQA n_kv=1/d_ff512/E4/vocab4096，csa compress=4/latent=128/local_window=32，
hetero θ10k/full(local)+θ160k/partial0.25(global)，sliding_window=128，
AttnRes block=2，tie/post_norm/qk_norm，quantile，z/aux=1e-4，pad_id=256，max_seq=2048。

| 项 | 结果 |
|---|---|
| 权重形状（MQA 证据） | CSA `wk` `[64,128]` = PyT `k_down`；Global `wk` `[64,512]` = PyT `k_proj` |
| tie 保持 | `P["head"] is P["emb"]` → **True** |
| loss（ORV / PyT） | 8.3929204941 / 8.3929147720；**rel = 6.82e-7** |
| QKmax（4×8） | max_abs 2.86e-5；**max_rel = 9.55e-7** |
| 梯度（max_abs / ref_max） | global_wq 2.48e-6、global_wk 2.60e-6、csa_wq 2.49e-6、csa_wk 2.16e-6、csa_wkv 2.74e-6、emb 2.38e-6 |
| 原始梯度 max_abs | global_wq 9.97e-10、global_wk 2.42e-9、csa_wq 5.36e-8、csa_wk 3.15e-7、csa_wkv 1.95e-7、emb 1.84e-7 |

### 3) SWA 直测
PyT `GlobalAttention(cfg, is_global=False)`（n_q=4,n_kv=1,d=128,sliding_window=8,T=16）
vs ORV `_attention_qk_norm(..., sliding_window=8)`：
输出 **max_abs 7.45e-8**；QKmax **max_abs 1.91e-6**。

## ★ 重要：parity 权重加载的 tie 缺陷（多步漂移的主因之一）

`faithful_parity.set_orv` 旧实现给每个参数叶子各造一个新 Tensor，把 `P["head"]` 从
`P["emb"]` 拆成了两个独立张量（初始值相同 ⇒ step0 logits 逐位一致，但 step1 起
优化器看到两个参数、各只拿自己那条路径的梯度与一份 AdamW 状态；PyT 的 tied 参数是
**两条路径梯度之和 + 一份状态**）。已用 `id(node)` memo 修复，`build_pairs` 现在
保持 `P["head"] is P["emb"]`。真实 ORV 训练器 `CLI.build` 本来就保持 tied，不受影响。

修复后重跑 `loss_curve_parity.py --csa 4 --faithful --quantile --pad-id 256 --steps 10`
（d512/L4/E4/n_q8/d_ff2048/vocab96000/seq256）：

| 指标 | 修复前（早期 s10b，tie 被拆开） | 修复后（本轮） |
|---|---|---|
| rel diff（全程） | max 5.18e-3 | **max 1.65e-6 / median 1.35e-6** |
| final rel | 2.32e-4 | **1.57e-6** |
| loss_first / loss_last（ORV） | — | 11.5752401 / 11.5426788（PyT：11.5752220 / 11.5426607） |

⇒ 之前观察到的多步 loss/gnorm 漂移主要是 **parity harness 的 tie bug**，不是 ORV
数学或优化器实现问题；修复后 10 步 loss 保持 ~1.5e-6 相对差（机器精度累计量级）。

## 单测

`tests/test_hetero_rope.py`（CPU）：rot_dim 规则、partial RoPE 与 numpy 参考、
直通段逐位不变、rot_dim==d_k 与 v3_rope 逐位一致、causal+window 掩码与
`attention_head_max(window)` 逐头一致、V3 1.5B 预设字段/旧默认兼容/新参数生效/
RoPE 表形状（global 16 / local 64）。

选测：`test_hetero_rope.py + test_qk_clip.py + test_moe_balance.py + test_v3_pretrain.py +
test_v3_attnres.py + test_v3_moe_route.py` ⇒ **47 passed**。

## 边界与后续

- 参考实现里 `sliding_window` 只作用于 `GlobalAttention(is_global=False)`（即非全局
  GlobalAttention；V3 1.5B 的 `csa_compress=4` 下非全局层是 CSA，实际局部窗是
  CSA `local_window=128`，已接线并在本轮对拍中生效）。mixed 3:1 的 Global 层是
  `is_global=True`，参考实现本身不用 SWA（ORV 一致，未误加）。ORV 的 layer kind 目前
  只有 `csa/global`；若未来要跑 `csa_compress=1` 的 w10m 类布局，需要增加
  `local-causal` 层类型并在 forward_loss 给非全局 GlobalAttention 传 `sliding_window`。
- 16 层/16 专家/seq1024 的 1.5B 完整配置对拍与 V100 显存/速度实测留到后续轮次
  （本轮以中尺寸 + 预设字段全覆盖验证了 MQA/hetero/partial/CSA-window/AttnRes 路径）。

