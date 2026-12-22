# Round 52：RTX 5090 上的 ORV 主线验证（满配置多步 / 同初值满配置对拍 / accum>1 的 aux 梯度缩放 bug）

> 日期：2026-12-22（AutoDL RTX 5090 32GB 卡时 16:23–19:2x，实际实验 16:26–17:5x）
> 基线：ORV 1.0.37 + R51 速度修复；本轮修复一个 **accum>1 时梯度检查点内 MoE aux/z-loss 梯度没有跟随 1/accum 缩放** 的严重数学 bug。
> 原则：只报告实测数字；未闭合项明确列出，不把「接近」写成「严格对齐」。

## 0. 一句话结论

- **满配置 B4×48 / seq1024 首次连续跑完 3 步与 10 步**（V100 R45 的 2-step 因主机重启未完成）：
  - 3 步：37.63 / 38.36 / 38.48s（默认初值、修复前）；修复后 PyT 同初值 3 步：38.31 / 40.20 / 39.42s；修复后默认初值 10 步：39.44s 平均 / 39.67s 稳态，CE 11.6713 → 11.5516，无 spike（§6）。
  - 峰值约 32.1 GiB（32,607 MiB 卡），无 NaN、无崩溃、spikes=0。
- **发现并修复了满配置 gnorm 比 PyT 高 ~30% 的根因**：`v3_train_cli.py` 的 checkpoint 反向把 `_aux_sum` 直接加到 `(sub * g).sum()` 上，**没有乘外层 loss 的 `1/accum`**。accum=1 逐位无影响；accum=48 时 aux 梯度被放大 48 倍。
  - 修复前 PyT 同初值满配置：ORV gnorm **1.0461**（step0）vs PyT **0.8041**；router 梯度约 56×；attn/embed 等约 1.6–2×。
  - 修复后 ORV step0 gnorm **0.804523** vs PyT fp32 **0.804298**（rel 2.8e-4）；step0 CE **11.67114073** vs **11.67114902**（rel **7.1e-7**）。
  - 但多步后仍有小漂移：step1/2 loss rel 1.3e-4 / 2.0e-5，gnorm rel 1.07% / 0.55%（不是 1e-6 级严格对齐；见 §5/§8）。
- **5090 上复跑 seq1024 B1 2-step strict parity 通过**：loss rel 8.13e-8 / 1.65e-7，gnorm rel 1.11e-6 / 8.31e-7，weights max_rel 2.22e-3（fp32 NS/state，B1 非生产配置）。
- **速度（同一张 5090、同一 2 分片数据、同为 fp32 精度）**：ORV 修复后 39.31s/步 vs PyT `--amp fp32` 29.34s/步 → ORV **慢约 1.34×**；PyT `--amp fp16` 稳态约 54s/步（但 5090 上 fp16 反而比 fp32 慢，且是不同精度，不能混比）。**速度尚未对齐/超越 PyT fp32**。
- 顺带发现 PyT 参考代码 `train_v3.py` 的 `--amp fp32` 分支缺失 `aux = model.aux_loss()`（`UnboundLocalError`）；在 5090 副本修复后才跑通 fp32 对照。生产走 fp16 路径，不受此 bug 影响。

## 1. 硬件 / 软件 / 数据

- AutoDL 实例：RTX 5090 32,607 MiB × 1，Ubuntu 22.04，driver 595.71.05，CUDA 12.8（`/usr/local/cuda-12.8`），208 CPU，1 TiB RAM。
- Python 3.12.3（`/root/miniconda3/bin/python`），torch 2.8.0+cu128，numpy 可用；pytest 9.2.0 后装。
- ORV 运行代码：`/root/autodl-tmp/r52/orv_1036/python`（R51 修复后代码；`train/__init__.py` md5 与本地 1.0.37 相同；fallback 版本字符串仍 1.0.36，不影响代码）；PyT 参考：`/root/autodl-tmp/r52/03_src/train_v3.py`、`model_v3.py`、`optim_v3.py`。
- **数据不是全量 1328 分片**：只上传 V100 的 `packed_1024/train/part-00000.npz`、`part-00001.npz`（79 MB、8,000 windows、8.192M tokens）。这是**真实 packed_1024 子集**（全量 51.87GB 未上传）；所有 ORV/PyT 5090 对照都在同一子集、同一 order 上做。
- **数据顺序已验证一致**：`PackedCorpus`（ORV）与 `PackedDataset`（PyT）在 seed42、2 分片下，前 3 步 ×48 micro-batch ×B4 的 ids/labels/seg **逐元素相同（0 mismatch）**；脚本 `check_data_order_5090.py`。
- 满配置命令（bench_5090.py；与 V100 R51 同超参，只换路径）：
  `--preset save_v3_1_5b --seq 1024 --max-seq 1024 --batch 4 --accum 48 --opt muon --lr 5.2e-4 --muon-lr 0.042 --muon-adjust match_rms_adamw --ns-steps 5 --ns-dtype fp16 --muon-state-dtype fp16 --wd 0.1 --momentum 0.95 --grad-clip 1.0 --warmup-steps 2000 --min-lr-ratio 0.02 --amp off --grad-ckpt --ce-chunk 512 --qk-telemetry-every 4 --log-every 1 --seed 42 --no-final-save`，`TG_CE_FAST=1`（fast CE）、`--qk-clip-tau 100`（默认；qkmax<41…43 不触发裁剪）。

## 2. 修复前：5090 满配置 3 步与 PyT 对照

### 2.1 ORV（默认 ORV seed42 初始化；TG_CE_FAST=1；amp off＋grad_ckpt）

| step | loss (CE+aux) | CE | aux | gnorm | sec | tok/s | qkmax | clipped |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 11.698340 | 11.671279 | 0.027061 | 1.0723 | 37.63 | 5224.8 | 41.3359 | 0 |
| 1 | 11.706550 | 11.679419 | 0.027131 | 1.1354 | 38.36 | 5125.9 | 41.3359 | 0 |
| 2 | 11.695899 | 11.668801 | 0.027097 | 1.1265 | 38.48 | 5109.9 | 41.3359 | 0 |

- wall 148.37s（含 build 25.31s）；nvidia peak **32110 MiB**；pool live 18.047 GiB；spikes=[]。
- qkoff 3 步：37.54/37.83s 稳态，tok/s 5197，loss/gnorm 与 qk-on 完全一致（qkmax<100，qkclip 不触发；仅遥测 1.5% 开销差）。
- **这是 5090 上首次完成满配置 3 步**；R45 的「满配置无法多步」在 5090 上解除（属硬件/主机问题，不是 ORV 崩溃）。

### 2.2 PyT 生产配方（amp fp16 + GradScaler；moe_impl=sorted；同数据/seed42/同 2 分片）

| step | loss (CE；训练日志只记 CE) | gnorm | tok/s | 累计到该步 |
|---:|---:|---:|---:|---|
| 1 | 11.6709 | 0.801 | 2173 | 91s（含首步 warmup） |
| 2 | 11.6712 | 0.856 | 2673 | 56s |
| 3 | 11.6653 | 0.828 | 2969 | 52s |

- 3 步 elapsed 3.5 min；平均 tok/s 2828.1；SCAN peak 25.93GB；0 spikes。
- **注意**：PyT am16 的 loss 日志是 CE（不含 aux，aux≈0.027）；ORV 的 `loss` 是 CE+aux。比较时用 ORV `ce_loss` 对 PyT `loss`。

### 2.3 PyT `--amp fp32` 3 步（修复 fp32 aux bug 后，同数据/seed）

| step | loss (CE) | gnorm | aux | step_sec | peak_gb |
|---:|---:|---:|---:|---:|---:|
| 1 | 11.67114902 | 0.8042979 | 0.0270514 | 30.94 | 22.48 |
| 2 | 11.67116566 | 0.8601687 | 0.0272307 | 28.41 | 25.90 |
| 3 | 11.66538793 | 0.8232682 | 0.0271314 | 28.66 | 25.90 |

- 平均 tok/s 6011.5；loss/gnorm 与 amp16 接近（5120 上 amp16 没有更快，反而慢；见 §7）。
- **PyT 参考代码 bug**：`train_v3.py` fp32 分支 `total = (loss + self.model.aux_loss()) * scale` 之后 `return float(loss.item()), float(aux.item())`，但 `aux` 未赋值 → `UnboundLocalError`；`amp=fp16` 分支正常。已在 5090 参考副本补齐 `aux = self.model.aux_loss()`（备份 `train_v3.py.bak_r52_fp32aux`）。这说明 `--amp fp32` 路径在之前的生产中未被跑过；本次只作为对照用。

## 3. 定位 gnorm 差异（不是初值 / 不是 AMP）

1. **不是初值**：用临时 env hook（`TG_INIT_FROM_PYT`）把 PyT `torch.manual_seed(42)` 的初始权重按 `faithful_parity.map_weights/set_orv` 映射进 ORV；修复前 ORV 满配置 3 步：
   - CE 11.67114 / 11.67308 / 11.66611；qkmax 43.12196（PyT 日志 43.1）→ 前向/数据/初值已对齐；
   - 但 gnorm **1.04608 / 1.18624 / 1.08833** vs PyT(fp32) **0.80430 / 0.86017 / 0.82327**（高约 30%）；所以差异不是初值造成。
2. **不是 AMP fp16 造成**：PyT `--amp fp32` gnorm 0.8043，与 amp fp16 的 0.801 基本相同；ORV 同初值仍是 1.046 → 差异在 ORV 梯度语义/缩放。
3. **逐参数梯度 dump**：ORV `TG_DP_DUMP_GRADS=<prefix>`（已在 v3_pretrain，输出每参数平方和）；PyT 参考副本临时加 `TG_PYT_DUMP_GRADS=<prefix>`（在 `optim_step` 的 unscale 之后/裁剪之前 dump，备份 `train_v3.py.bak_r52_gdump`）。把 ORV `param_slots` 名规范成 PyT 名（注意 `set_orv` 之后 `P` 的字典顺序变了，必须按 **运行后** 的 `_named_params_pyt` 映射；否则会得出「梯度错位」的假象）。
4. **关键 A/B：B4（batch=4）、accum=1、同初值**
   - ORV gnorm **4.447253** vs PyT **4.447232**（rel 4.6e-6）；逐参数 1024 项中仅 35 项 rel>1e-4（均为 ~1e-9 的 gate/q_norm 等极小梯度），类别总平方和全部比值≈1.000。
   - ⇒ **accum=1 时梯度严格对齐**；问题只出现在 `accum>1`。
5. **accum=48、同初值：逐参数**
   - router 类梯度 ORV/PyT ≈ **49–134×**；`shared_experts.w1/w2/w3`、`attn.o_proj/kv_down/v_down/embed/ln1` 等 ≈ **1.6–2.0×**；总 gnorm 1.30×。
   - 这个「约 48 倍」的 router/aux 梯度 + 全体 backbone 额外 aux 梯度，指向 **checkpoint 内 recompute 的 aux/z-loss 项没有按 1/accum 缩放**。

## 4. 根因与修复（`v3_train_cli.py` / `v3_pretrain.py`）

`v3_train_cli.py::_checkpoint_layer` 与 `_checkpoint_layer_multi` 的反向：

```python
# 修复前（R34 起的实现）
_comb = (sub * _gt).sum() + _aux_sum          # 只有 sub 乘了上游 g（含 1/accum）；_aux_sum 没有
_comb.backward()
```

- 训练循环对外层 loss 做了 `(loss * _accum_scale).backward()`；`_gt` 是上游梯度，已带 `1/accum`；`_aux_sum` 是 checkpoint 重算时捕获的 MoE aux/z-loss 项，**直接加到 loss 上，未乘 `_accum_scale`**。
- 因此：`accum=1`（scale=1）完全正常（因此 R34/R36/R48 的所有 accum=1 对拍都通过）；`accum=48` 时 aux 梯度相对 CE 被放大 48×。
- 修复：
  - `v3_train_cli.py` 新增模块级 `_LOSS_BACKWARD_SCALE = 1.0`；两个 checkpoint 反向改为
    `_comb = (sub * _gt).sum() + _aux_sum * _LOSS_BACKWARD_SCALE`。
  - `v3_pretrain.py` 在每次 micro backward 前后设置/恢复 `CLI._LOSS_BACKWARD_SCALE = 1.0 if _accum == 1 else _accum_scale`（`try/finally`；不改变 accum==1 行为，逐位不变）。
  - 测试：`tests/test_v3_grad_ckpt_aux.py` 扩展 `run(ckpt, loss_scale)`，在 `loss_scale=0.25` 与 `1/48` 下断言 checkpoint 与 no-ckpt 的 gnorm/逐参数梯度一致，并断言 scaled loss 的 gnorm 与未缩放成比例。**5090 上 `pytest -q tests/test_v3_grad_ckpt_aux.py` → 1 passed（6.77s）**。

### 修复后 A/B（同初值 PyT-init、同数据、同 seed42、amp off vs PyT fp32）

| step | ORV CE | ORV gnorm | PyT CE | PyT gnorm | CE rel | gnorm rel |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 11.67114073 | 0.804523 | 11.67114902 | 0.804298 | **7.1e-7** | **2.80e-4** |
| 1 | 11.67268470 | 0.869353 | 11.67116566 | 0.860169 | 1.30e-4 | 1.07% |
| 2 | 11.66514941 | 0.827813 | 11.66538793 | 0.823268 | 2.02e-5 | 5.5e-4 |
| 0-exact | 11.67111852 | 0.804523 | 11.67114902 | 0.804298 | 2.6e-6 | 2.80e-4 |

- ORV aux 0.02703655 / 0.02721062 / 0.02712373；PyT aux 0.02705140 / 0.02723070 / 0.02713141（rel ~5e-4 / 7e-4 / 3e-4）。
- 修复前→后：step0 gnorm **1.04608 → 0.804523**（-23%），CE 不变；与 PyT 的 gnorm 相对差 **30% → 0.028%**。
- 注意：仍非 1e-6 级严格对齐，尤其 step1（loss rel 1.3e-4、gnorm rel 1.1%）：可能来自 fast CE、`moe_impl`（ORV mask 路由 vs PyT sorted）、profiling/数值路径等；**不能宣称满配置 3 步严格对齐已完成**。下一步用 `TG_CE_FAST=0` 与 per-param step1 再定位。
- **exact CE 对照（`TG_CE_FAST=0`，同 PyT-init，满配置 1 步）**：CE **11.67111852**、gnorm **0.8045231549479366**（与 fast CE 的 gnorm **逐位相同**）、aux 0.02703655、sec **250.999s**（fast CE 38.31s 的 **6.55×**）、peak 32110 MiB。⇒ 剩余 step0 gnorm 差（0.804523 vs PyT 0.804298，rel 2.8e-4）**不是 fast CE 造成**；更可能在 MoE mask-vs-sorted 路由、aux 统计/累加顺序等。fast CE 的 loss 与 exact 差 2.22e-5、gnorm 逐位相同 ⇒ 继续把 fast CE 作为满配置速度路径合理（严格对拍时可切 exact）。
- **step1 逐参数定位（`gdump_*_s2`：ORV/PyT 各 2 步同初值 dump）**：
  - step0 逐参数：大参数（attn 投影/专家/embed/router）ORV/PyT 比值多在 **0.998–1.003**；最大相对差项都是 ~1e-10–1e-9 的 `attn.gate`、以及 64 维 `q_norm/k_norm` 小参数。无单项大错位；gnorm 2.8e-4 是大量 0.1–0.3% 小差（MoE mask-vs-sorted / 累加顺序 / aux 梯度路径）累积。
  - step1：ORV gnorm **0.869090** vs PyT **0.860149**（+1.04%；与之前 3 步的 +1.07% 一致）。逐参数最大漂移：`attn.k_norm` 类别 1.293×（如 blocks.0.k_norm 1.294×）、router 0.928×、blocks.3 expert1 w1/w2/w3 ≈0.74×；多数大参数 ±1–5%。这是 step0 小差经一步 optimizer 更新放大的形态；下一步比较 **step0 后权重**（ORV vs PyT）以及 `ns_dtype=fp32` / `moe_impl=sorted` 的 A/B，不能凭此断言是 optimizer 还是路由。
- **`ns_dtype=fp32` + `muon-state-dtype=fp32` A/B（同 PyT-init，3 步）**：CE 11.67114073 / 11.67268832 / 11.66515427；gnorm 0.804523 / **0.869303** / 0.827891（vs fp16 NS/state 的 0.804523 / 0.869090 / 0.827813）；step2 才出现极小幅差；step 用时 48.49 / 49.17 / 50.20s（比 fp16 慢 ~10s/步，peak live 20.71 GiB）。⇒ **NS/state fp16 精度不是 step1 漂移的原因**；fp16 NS/state 可继续作为生产默认（更快且不改变结果到可疑程度）。剩余漂移更可能来自梯度路径（MoE mask-vs-sorted / 累加顺序 / aux 统计）或优化器更新式本身；待 step0 权重级 A/B。
- **PyT `--moe-impl mask` 1 步 A/B**（同数据/seed/PyT fp32）：loss **11.67114210**、gnorm **0.80409586**、aux 0.02705142、qkmax 43.121914、step 38.33s。 
  - ORV（mask 路由）vs PyT mask：CE rel **1.2e-7**、gnorm rel **5.3e-4**；PyT mask vs PyT sorted 的 gnorm 本身差 **2.5e-4**（mask 0.8040959 < sorted 0.8042979）。
  - ⇒ ORV 的前向/CE 与 PyT mask 更贴（1.2e-7），但 gnorm 残差仍 ~5e-4，且 ORV 更接近 sorted 而非 mask；**MoE mask-vs-sorted 不是唯一/主要解释**；残差更像 aux 梯度/归约顺序/浮点路径的 ~1e-4–1e-3 小差（非 gross bug）。下一步做 step0 权重级 A/B 与 aux-off 对照。

## 5. 5090 上 seq1024 B1 2-step strict parity（与 R36 同脚本：`parity_15b_seq1024_5090.py`）

- B=1、seq=1024、fp32 NS/state、grad_ckpt=1、ce_chunk=512、PyT sorted、同初值映射；2 步随机 token（seed 2026）。
- PYT：loss 11.72462845 / 11.53909969；gnorm 8.68535423 / 7.29164314。
- ORV：loss 11.72462749 / 11.53909779；gnorm 8.68534462 / 7.29164920。
- loss total rel：**8.13e-8 / 1.65e-7**；gnorm rel：**1.11e-6 / 8.31e-7**；aux rel 1.35e-7 / 2.59e-7。
- 1090 个参数、missing 0；权重 max_abs **2.32e-4**、max_rel **2.22e-3**、平均逐位相等 13.3%；worst 为 layer15 专家 w3。
- 说明 sm120/5090 上 ORV 核心算子 + grad ckpt + aux 的数学路径可复现 R36 的 V100 结果；不是满配置/生产精度。

## 6. 修复后 10 步满配置（默认 ORV seed42 初值；fast CE；amp off；grad_ckpt；B4×48）

- 命令：`bench_5090.py --tag full_fast_fix_qkon_s10 --stop-at 10`；`results/full_fast_fix_qkon_s10/train_log.jsonl`。
- 平均 **39.442s/步**、稳态 **39.670s/步**（tok/s 4956）；nvidia peak **32110 MiB**；wall 包含 build；spikes=[]；qkmax 41.34→45.38，qk_clipped=0。
- 10 步轨迹：

| step | CE | aux | gnorm | sec | tok/s |
|---:|---:|---:|---:|---:|---:|
| 0 | 11.67127871 | 0.027061 | 0.872025 | 38.18 | 5149 |
| 1 | 11.67942451 | 0.027142 | 0.891501 | 38.88 | 5057 |
| 2 | 11.66849428 | 0.027136 | 0.899741 | 38.85 | 5061 |
| 3 | 11.65956262 | 0.027098 | 0.909712 | 40.16 | 4896 |
| 4 | 11.65607298 | 0.027121 | 0.934378 | 39.32 | 5000 |
| 5 | 11.64146218 | 0.027164 | 0.989871 | 40.66 | 4835 |
| 6 | 11.62928917 | 0.027163 | 0.918614 | 39.89 | 4929 |
| 7 | 11.60840577 | 0.027121 | 0.968690 | 39.80 | 4940 |
| 8 | 11.58510240 | 0.027126 | 0.987956 | 39.20 | 5015 |
| 9 | 11.55164893 | 0.027110 | 1.079535 | 39.48 | 4979 |

- CE 10 步下降 **0.1196**（11.6713→11.5516），aux 稳定 0.0271，无 loss spike；仅证明「多步稳定 + 开始学习」，不是收敛/质量评测。
- 注意：这 10 步的 gnorm 是修复后的值（约 0.87–1.08），与修复前 3 步的 1.07–1.14 不可直接比较。

## 7. 速度对照（重要口径）

| 平台 / 配置 | ORV fast（amp off、grad_ckpt） | PyT 生产（amp fp16） | PyT fp32（本卡对照） |
|---|---:|---:|---:|
| V100 32GB（R51 / 生产日志） | 94.73s/步（3 步均值 94.7；qkoff 90.05） | 56.22s/步 | 未测 |
| RTX 5090（本轮，同 2 分片） | 修复前 3 步 38.15s；修复后 3 步 39.31s；qkoff 37.54s | 稳态约 54s/步（step2/3 56/52；step1 含启动 91s） | **29.34s/步（30.94/28.41/28.66）** |

- 同精度（均 fp32/amp off）：**5090 上 ORV 39.3s vs PyT fp32 29.3s → ORV 慢约 1.34×**；V100 上 PyT fp32 未测。
- 跨精度：5090 ORV amp off **比 PyT amp16 快约 1.38×**；V100 ORV amp off 比 PyT amp16 慢 1.68×。**不能拿 5090 的「比 PyT amp16 快」声称全面速度达标**。
- 5090 上 PyT amp16（54s）比 PyT fp32（29s）慢，是 torch 2.8+cu128 在该卡的实测现象；提示 PyT amp16 自身仍是生产日志口径，需同精度比较才能判断引擎快慢。
- 峰值：ORV 满配置 **32108–32110 MiB**（卡 32607 MiB，余约 0.5 GiB）；PyT fp32 peak 25.90GB（`peak_gb` 来自 torch allocator）；PyT amp16 SCAN peak 25.93GB。**ORV 显存仍高约 5–6GB**。

## 8. 未闭合 / 下一步（不夸大）

1. **满配置长程严格对齐**：修复后 step0 已很接近（CE 7e-7、gnorm 2.8e-4），但 step1 仍有 loss 1.3e-4 / gnorm 1.04–1.07% 漂移；exact CE 已排除（gnorm 逐位相同）、NS/state fp32 也已排除（不作改善且慢 ~10s/步）、PyT mask A/B 亦未解释（ORV CE vs mask 1.2e-7，gnorm rel 5.3e-4；mask 本身只差 sorted 2.5e-4）；step1 逐参数显示是 step0 小差经 optimizer 放大的形态（`attn.k_norm` 1.29×、router 0.93×、个别专家 0.74×，多数 ±1–5%）；下一步比较 step0 后权重与 aux-off；不得宣称「满配置严格对齐」已完成。
2. **真正 AMP（autocast fp16 + GradScaler）**：ORV 仍 amp off/gemm（纯 fp32）；本轮 PyT fp16 与 fp32 都测了，但 ORV 没做真 AMP；这是速度/显存与生产配方对齐的主要缺口。
3. **速度**：同精度 5090 上 ORV 仍慢 ~1.34×；V100 上差距更大；需要 CUDA Graph/更少 launch/AMP。R51 已修 detach/fastCE；剩余主要是 checkpoint 重算、Python/发射与 Muon NS。
4. **数据范围**：5090 仅 2/1328 分片（真实子集）；全量 51.87GB 未上传；满配置 10 步只是稳定性，不是收敛性/质量评测。
5. **PyT 侧**：`--amp fp32` 的 aux bug 已修（仅 5090 参考副本）；V100 上 PyT fp32 未测；生产日志的 gnorm 0.781（V100）与 5090 的 0.80 不能混为一谈。
6. **1M–10M 上下文 / 扩散基础 / ROCm-Vulkan 后端抽象**：本轮未做（4 个调研子智能体全部因账号配额 HTTP 402 失败，无产出）；按用户指示 CUDA 对齐优先，后端抽象为提前准备。
7. 本轮修复**尚未**发 PyPI 1.0.38（1.0.37 已发布但有 accum>1 aux 缩放 bug；是否发布 1.0.38 待用户决定）。

## 9. 证据路径

- 本机 staging：`D:\DSH-Workspace\TGAI-对话档案\_r52_5090\`
  - `results_5090/`：`orv_full_s3_train_log.jsonl`、`orv_full_pytinit_fix_train_log.jsonl`、`orv_full_pytinit_fix_result.json`、`pyt_full_s3_run.log`、`pyt_full_fp32_s3_run.log`、`pyt_full_fp32_s3_history.json`、`parity_seq1024_5090.log`、`gdump_orv_step0.json`、`gdump_pyt_step0.json`、`gdump_orv_b4acc1_step0.json`、`gdump_pyt_b4acc1_step0.json`、`orv_param_names_pytinit.json` 等。
  - 10 步结果（完成后）：`full_fast_fix_qkon_s10/`。
- 5090 上：`/root/autodl-tmp/r52/results/`；ORV overlay `/root/autodl-tmp/r52/orv_1036`（v3_pretrain/v3_train_cli 修改，`.bak_r52_*` 备份）；PyT 参考 `/root/autodl-tmp/r52/03_src`（`train_v3.py` 修改及 `.bak_r52_*`）。
- 关键脚本：`/root/autodl-tmp/r52/bench_5090.py`、`check_data_order_5090.py`、`parity_15b_seq1024_5090.py`、`map_orv_params_pytinit.py`。

## 10. 10 步结果

见 §6 表。原始 log：`D:\DSH-Workspace\TGAI-对话档案\_r52_5090\results_5090\orv_full_fix_s10_train_log.jsonl`、`orv_full_fix_s10_result.json`；远端 `/root/autodl-tmp/r52/results/full_fast_fix_qkon_s10/`。
