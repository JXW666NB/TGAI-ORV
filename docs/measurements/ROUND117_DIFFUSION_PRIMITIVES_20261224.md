# R117 — 扩散模型 / 扩散语言模型训练基础原语（`diffusion.py`）+ 速度基准 vs torch

> 用户指示：为扩散语言模型和扩散模型训练设立基础；**数学对齐 + 速度对齐或超越**（照搬 PyT 的方法/语义）。
> 环境：本机 CPU，torch 2.13.0+cpu（基准同机对比）；ORV CPU numpy。

## 1. 新增模块 `python/tgai_go/train/diffusion.py`（通用原语，不绑定任何论文模型）

| 组 | API | 说明 |
|---|---|---|
| beta 调度 | `linear_beta_schedule(T, beta_start=1e-4, beta_end=0.02)`、`cosine_beta_schedule(T, s=0.008)`（IDDPM）、`scaled_cosine_beta_schedule(T, s, alpha_max)`、`sigmoid_beta_schedule(T, start=-3, end=3, tau=1)`、`make_beta_schedule(name, T, **kw)` | 返回 float64 betas（clip 到 [0,0.999]） |
| `NoiseSchedule` | `NoiseSchedule(T, schedule="linear"|"cosine"|"scaled_cosine"|"sigmoid", ...)` 或 `betas=` | 属性：`betas/alphas/alphas_cumprod/alphas_cumprod_prev/sqrt_alphas_cumprod/sqrt_one_minus_alphas_cumprod/posterior_variance/posterior_log_variance_clipped/posterior_mean_coef1/2/snr`；`as_tensors()` → dict of float32 Tensor |
| 训练/采样 helper | `q_sample(x0, t, noise)`、`predict_x0_from_noise(xt, t, eps)`、`q_posterior_mean_variance(x0, xt, t)`、`ddim_step(xt, t, t_prev, eps_pred, eta=0)`、`ddp_weights(t, clamp_max=None)`（SNR-DDP：min(SNR+1, cap)）、`min_snr_weight(t, gamma=5)`、`elbo_weights(t, mode="ddpm"|"importance")` | numpy float32；`t` 为 1-D 索引数组（按 batch 广播到 x 的每一维） |
| 工具 | `schedule_from_alphas_cumprod(ac)`、`space_timesteps(T, k|{"ddim":stride})`、`snr(schedule_or_betas, t)`、`ddim_eta_schedule(T, eta)` | |
| timestep embedding | `sinusoidal_timestep_embedding(timesteps, dim, max_period=10000.0)` → Tensor float32 (N, dim)：前 dim/2 sin、后 dim/2 cos；`freq_i = exp(-ln(max_period)·i/(dim/2))`（DiT/IDDPM 同款） | 可用于 AdaLN-Zero / DiT 条件 |
| masked diffusion | `masked_diffusion_mask_probs(T, schedule="linear"|"cosine", s=0)` → (T,)：`linear: t/T`（t=0→0, t=T-1→(T-1)/T）、`cosine: 1-cos(π/2·t/T)`；`masked_diffusion_weights(T)` → 归一化 `Σw=1`、t=0 权重最大（`T/(t+1)` 归一） | 吸收态 masked LM（LLaDA/MDLM 类）通用量 |

**导出**：`__init__.py` 末尾 `from . import diffusion as diffusion` + `T.NoiseSchedule / T.sinusoidal_timestep_embedding /
T.masked_diffusion_mask_probs / T.masked_diffusion_weights`。

## 2. 数学对齐（`tests/test_diffusion_r117.py` **10 passed**；独立重推公式对拍）

- linear：betas 首尾值；`alphas_cumprod == cumprod(1-beta)`、严格递减；`sqrt_ab²+sqrt_1mab²=1`（≤1e-12）。
- cosine：独立重算 IDDPM `cos(((t/T)+s)/(1+s)·π/2)²` 归一化 → betas 完全一致（≤1e-12）；ac[0]>0.999、ac[-1]<1e-6。
- sigmoid：独立 `1/(1+exp(-linspace(-3,3,N)))` clip → 一致。
- `q_sample`：独立 `sqrt(ab_t)x0 + sqrt(1-ab_t)eps` 对拍（4×3×2、t=[0,5,20,49]）≤1e-6；`predict_x0_from_noise` 往返误差 ≤2e-5。
- `q_posterior_mean_variance`：独立 c1/c2 公式对拍。
- `ddim_step(eta=0)`：独立 x0→deterministic 公式对拍。
- `sinusoidal_timestep_embedding`：独立 freqs/ang/`[sin|cos]` 对拍 ≤1e-6；t=0 → [0..0,1..1]。
- `masked_diffusion_mask_probs/weights`：值/单调/归一（Σw=1）。
- `space_timesteps`：k 个等间隔（含 0、T-1）；`{"ddim":20}` → [0,20,...,80,99]。
- `schedule_from_alphas_cumprod` 往返一致。
- （自审修掉的 3 处**我自己的**错误：① posterior_mean_coef1+coef2 恒等于 1 的断言是错的——t=999 时 ≈0.99，已删；② `masked_diffusion_weights` 归一化写错（mean≈0.29 而非 1/T）→ 改为 `w=T/(t+1)` 后除以 sum（Σw=1）；③ `t=0` 时 coef2=0（非 >0）断言改 `>=0`。④ `sigmoid_beta_schedule` 删了死代码 `np.sigmoid_(None)` 并改为 SD 常用 sigmoid 映射。）

## 3. 速度基准 vs torch（本机 CPU，同机；bench 函数取重复均值，单位 us）

> **R119 更正**：R117 初版基准没有设 `torch.set_num_threads(1)`，torch 默认用 8 线程而 numpy 是单线程 →
> 得到的「torch 快 3.8×」是**线程数不对等**的结论，作废。下表为**单线程 torch** 的公平对比。

| 操作 | ORV | torch（等价内联实现，单线程） | 比值 |
|---|---|---|---|
| `sinusoidal_timestep_embedding(1024×256)` 优化前（float64 + concatenate） | 2683 | ~1400 | 1.9× 慢 |
| 同上 优化后（float32 + 预分配 out[:, :half]=sin / out[:, half:]=cos） | 730 | 398 | **1.83× 慢** |
| `NoiseSchedule(1000, "cosine")` 构造（含 cumprod/后验/SNR） | 117 | 75（只算到 alphas_cumprod） | 1.55× |
| `q_sample` (64, 8, 64)，1000 步 | 66.8 | 66.1 | **1.01×** |
| `masked_diffusion_mask_probs(1000)` | 6.9 | 8.6 | **0.81×（更快）** |
| `T.tensor(embedding)` 包装（1024×64） | 138 | 395 | **0.35×（更快）** |

- **单线程下逐项**：`np.sin(ang)` 149us vs `torch.sin(t)` 172us（numpy 更快）；torch 默认 8 线程时 `torch.sin` 仅 41us。
  → 之前 14.3×/3.8× 的差距主要是**多线程 vs 单线程**，不是 numpy 固有慢。
- 公平对比结论：`sinusoidal_timestep_embedding` 仍 **1.83× 慢**（numpy 单线程 + 两次三角 + 拼接 vs torch 单线程的融合内核）；
  `q_sample` 1.01×；`mask_probs` 0.81×；embedding 包装 0.35×；schedule 1.55×。
- 优化前→后：float64+concatenate 2683us → float32+预分配 730us（**3.7× 提速**），仍保留。
- 未做：CUDA 版 embedding 内核（本机无 GPU；V100 在线但本轮未上）。

## 4. 回归

- `tests/test_diffusion_r117.py` **10 passed**；本机全量 **1684 passed, 113 skipped, 23 failed**（23 = 同一批 pre-existing；较 R116 的 1674 +10）。
- CHANGELOG / ROADMAP / OP_PARITY_MATRIX 加 R117 行。

## 5. 边界

- 全部 CPU numpy float32 实现（无 autograd：噪声调度/embedding 是常数/索引运算，不进梯度图）；`q_sample` 等输入输出为 numpy 数组（返回 float32 ndarray）。
- `ddim_step` 的 eta>0 随机分支只是占位（无 RNG 采样）；`elbo_weights("importance")` 是简化版。
- `masked_diffusion_*` 只给 mask 率与权重标量序列，不含具体 masked-LM loss 实现（模型层可自行用 `mask_probs[t]` 决定 mask 数）。
- 公式按标准文献（DDPM linear、IDDPM cosine、Stable Diffusion sigmoid、DDIM/DDP-weights、Min-SNR、DiT embedding）独立推导写在测试里。
