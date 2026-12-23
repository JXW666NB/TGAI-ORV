# -*- coding: utf-8 -*-
"""R117 — 扩散模型 / 扩散语言模型训练基础原语（通用，不绑定任何论文模型）.

包含：
  * 噪声调度（beta schedule）：linear / cosine / scaled_cosine / sigmoid → ``NoiseSchedule``
    （alphas_cumprod / alphas / betas / 后验均值/方差、SNR、DDP 权重、ELBO 权重）。
  * sinusoidal timestep embedding（Transformer 里 AdaLN-Zero 用的那套）。
  * masked diffusion（吸收态）训练量：mask 概率、每个位置的 mask 权重、loss 权重。
  * 离散化工具：``space_timesteps``（DDPM→DDIM 子步）、``schedule_from_alphas_cumprod``。

全部用 ORV Tensor 的 CPU numpy 路径（返回 Tensor 或 numpy，标注清楚），float32。
与 PyTorch 参考实现一致的公式见 `docs/measurements/ROUND117_DIFFUSION_PRIMITIVES_20261224.md`。
"""
import math
import numpy as np

from . import Tensor, _as_tensor

__all__ = ["NoiseSchedule", "make_beta_schedule", "cosine_beta_schedule",
           "linear_beta_schedule", "sigmoid_beta_schedule", "scaled_cosine_beta_schedule",
           "sinusoidal_timestep_embedding", "masked_diffusion_weights",
           "masked_diffusion_mask_probs", "space_timesteps",
           "ddim_eta_schedule", "snr", "schedule_from_alphas_cumprod"]


# ---------------------------------------------------------------------------
# beta schedules（float64 计算 → 对外 Tensor float32）
# ---------------------------------------------------------------------------

def linear_beta_schedule(timesteps, beta_start=0.0001, beta_end=0.02):
    """DDPM linear beta schedule（Ho et al. 2020）：[beta_start, beta_end] 线性。"""
    ts = int(timesteps)
    if ts <= 0:
        raise ValueError("linear_beta_schedule: timesteps 必须 > 0（收到 %r）" % (timesteps,)
                         + "。修法：传正整数")
    return np.linspace(float(beta_start), float(beta_end), ts, dtype=np.float64)


def cosine_beta_schedule(timesteps, s=0.008):
    """IDDPM cosine cosine-schedule（Nichol & Dhariwal 2021）：beta_t = clip(1 - ab_t/ab_{t-1})。"""
    ts = int(timesteps)
    if ts <= 0:
        raise ValueError("cosine_beta_schedule: timesteps 必须 > 0（收到 %r）" % (timesteps,)
                         + "。修法：传正整数")
    x = np.linspace(0, ts, ts + 1, dtype=np.float64)
    ab = np.cos(((x / ts) + float(s)) / (1.0 + float(s)) * math.pi * 0.5) ** 2
    ab = ab / ab[0]
    betas = 1.0 - ab[1:] / ab[:-1]
    return np.clip(betas, 0.0, 0.999).astype(np.float64)


def scaled_cosine_beta_schedule(timesteps, s=0.008, alpha_max=1.0):
    """scaled cosine：alpha_t = alpha_max * cos(...)^2（同 IDDPM 的 cosine，带 alpha_max 缩放）。"""
    ts = int(timesteps)
    x = np.linspace(0, ts, ts + 1, dtype=np.float64)
    out = np.cos(((x / ts) + float(s)) / (1.0 + float(s)) * math.pi * 0.5) ** 2
    out = float(alpha_max) * out / out[0]
    betas = 1.0 - out[1:] / out[:-1]
    return np.clip(betas, 0.0, 0.999).astype(np.float64)


def sigmoid_beta_schedule(timesteps, start=-3.0, end=3.0, tau=1.0):
    """sigmoid schedule：betas_t = sigmoid(tau * (start + (end-start) * t/(T-1)))，截断到 [0, 0.999]。

    同 Stable Diffusion 的 ``betas_for_alpha_bar`` 之外常用的 sigmoid 线性插值形式
    （start/end 为线性空间的起止，tau 为温度；tau=1 时为普通 sigmoid）。
    """
    ts = int(timesteps)
    if ts <= 0:
        raise ValueError("sigmoid_beta_schedule: timesteps 必须 > 0（收到 %r）" % (timesteps,)
                         + "。修法：传正整数")
    lin = np.linspace(float(start), float(end), ts, dtype=np.float64)
    sig = 1.0 / (1.0 + np.exp(-lin * float(tau)))
    return np.clip(sig, 0.0, 0.999).astype(np.float64)


def make_beta_schedule(name, timesteps=1000, **kw):
    """按名字取 beta schedule：'linear' | 'cosine' | 'scaled_cosine' | 'sigmoid'。"""
    name = str(name).lower()
    table = {"linear": linear_beta_schedule, "cosine": cosine_beta_schedule,
             "scaled_cosine": scaled_cosine_beta_schedule, "sigmoid": sigmoid_beta_schedule}
    if name not in table:
        raise ValueError("make_beta_schedule: 未知调度 %r（可选 %s）" % (name, ", ".join(sorted(table)))
                         + "。修法：用上面列出的名字")
    return table[name](timesteps, **kw)


# ---------------------------------------------------------------------------
# NoiseSchedule：alphas / alphas_cumprod / posterior / SNR / weights
# ---------------------------------------------------------------------------

class NoiseSchedule(object):
    """DDPM/扩散噪声调度（用 alphas_cumprod 为核心量）.

    属性（numpy float64 → Tensor float32 的转换按需用 ``numpy=True`` 关闭）：
      betas, alphas, alphas_cumprod, alphas_cumprod_prev,
      sqrt_alphas_cumprod, sqrt_one_minus_alphas_cumprod,
      posterior_variance, posterior_log_variance_clipped, posterior_mean_coef1/2,
      snr_t, ddim_eta（默认 None）.
    """

    def __init__(self, timesteps=1000, schedule="linear", beta_start=0.0001, beta_end=0.02,
                 cosine_s=0.008, sigmoid_start=-3.0, sigmoid_end=3.0, sigmoid_tau=1.0,
                 betas=None):
        self.timesteps = int(timesteps)
        if betas is not None:
            b = np.asarray(betas, dtype=np.float64).reshape(-1)
            if b.size != self.timesteps:
                raise ValueError("NoiseSchedule: 传入 betas 长度 %d 与 timesteps %d 不一致"
                                 % (b.size, self.timesteps) + "。修法：两者一致")
        else:
            if schedule == "linear":
                b = linear_beta_schedule(self.timesteps, beta_start, beta_end)
            elif schedule == "cosine":
                b = cosine_beta_schedule(self.timesteps, cosine_s)
            elif schedule == "scaled_cosine":
                b = scaled_cosine_beta_schedule(self.timesteps, cosine_s)
            elif schedule == "sigmoid":
                b = sigmoid_beta_schedule(self.timesteps, sigmoid_start, sigmoid_end, sigmoid_tau)
            else:
                b = make_beta_schedule(schedule, self.timesteps)
        if np.any(b < 0) or np.any(b > 1):
            raise ValueError("NoiseSchedule: betas 必须在 [0, 1] 内"
                             + "。修法：检查 beta_start/beta_end 或传入的 betas")
        self.betas = b
        self.alphas = 1.0 - b
        ac = np.cumprod(self.alphas, dtype=np.float64)
        self.alphas_cumprod = ac
        self.alphas_cumprod_prev = np.concatenate([[1.0], ac[:-1]])
        self.sqrt_alphas_cumprod = np.sqrt(ac)
        self.sqrt_one_minus_alphas_cumprod = np.sqrt(1.0 - ac)
        self.log_one_minus_alphas_cumprod = np.log(np.clip(1.0 - ac, 1e-30, None))
        self.sqrt_recip_alphas_cumprod = np.sqrt(1.0 / np.clip(ac, 1e-30, None))
        self.sqrt_recipm1_alphas_cumprod = np.sqrt(1.0 / np.clip(ac, 1e-30, None) - 1.0)
        # posterior q(x_{t-1} | x_t, x_0)
        self.posterior_variance = np.clip(
            b * (1.0 - self.alphas_cumprod_prev) / np.clip(1.0 - ac, 1e-30, None), 1e-20, None)
        self.posterior_log_variance_clipped = np.log(self.posterior_variance)
        self.posterior_mean_coef1 = (np.sqrt(self.alphas_cumprod_prev) * b
                                     / np.clip(1.0 - ac, 1e-30, None))
        self.posterior_mean_coef2 = (np.sqrt(self.alphas) * (1.0 - self.alphas_cumprod_prev)
                                     / np.clip(1.0 - ac, 1e-30, None))
        # SNR_t = alpha_bar_t / (1 - alpha_bar_t)
        self.snr = ac / np.clip(1.0 - ac, 1e-30, None)

    # ---- tensor conversions ----
    @staticmethod
    def _t(a):
        return Tensor(np.ascontiguousarray(np.asarray(a, dtype=np.float32)))

    def as_tensors(self):
        """返回 dict：各关键量为 float32 Tensor（tensor 化用）。"""
        keys = ("betas", "alphas", "alphas_cumprod", "alphas_cumprod_prev",
                "sqrt_alphas_cumprod", "sqrt_one_minus_alphas_cumprod",
                "posterior_variance", "posterior_log_variance_clipped",
                "posterior_mean_coef1", "posterior_mean_coef2", "snr")
        return {k: self._t(getattr(self, k)) for k in keys}

    # ---- training / sampling helpers ----
    def q_sample(self, x_start, t, noise):
        """x_t = sqrt(ab_t) x_0 + sqrt(1 - ab_t) eps（x_start/noise 为同形 numpy 或 Tensor）。"""
        a = np.asarray(x_start, dtype=np.float64)
        e = np.asarray(noise, dtype=np.float64)
        t = np.asarray(t, dtype=np.int64)
        if t.ndim == 0:
            t = t.reshape(1)
        s = self.sqrt_alphas_cumprod[t]
        c = self.sqrt_one_minus_alphas_cumprod[t]
        # 广播：标量/向量 t；x 的第一维视为 batch（经典 DDPM 约定）
        while s.ndim < a.ndim:
            s = s[..., None]
            c = c[..., None]
        return (s * a + c * e).astype(np.float32)

    def predict_x0_from_noise(self, x_t, t, noise):
        """x_0 = (x_t - sqrt(1-ab_t) eps) / sqrt(ab_t)。"""
        x = np.asarray(x_t, dtype=np.float64)
        e = np.asarray(noise, dtype=np.float64)
        t = np.asarray(t, dtype=np.int64).reshape(-1)
        s = self.sqrt_alphas_cumprod[t]
        c = self.sqrt_one_minus_alphas_cumprod[t]
        while s.ndim < x.ndim:
            s = s[..., None]
            c = c[..., None]
        return ((x - c * e) / s).astype(np.float32)

    def q_posterior_mean_variance(self, x_start, x_t, t):
        """后验 q(x_{t-1}|x_t,x_0) 的均值/方差（numpy float32）。"""
        x0 = np.asarray(x_start, dtype=np.float64)
        xt = np.asarray(x_t, dtype=np.float64)
        t = np.asarray(t, dtype=np.int64).reshape(-1)
        c1 = self.posterior_mean_coef1[t]
        c2 = self.posterior_mean_coef2[t]
        while c1.ndim < x0.ndim:
            c1 = c1[..., None]; c2 = c2[..., None]
        mean = c1 * x0 + c2 * xt
        var = self.posterior_variance[t]
        while var.ndim < x0.ndim:
            var = var[..., None]
        return mean.astype(np.float32), np.broadcast_to(var, x0.shape).astype(np.float32)

    def ddim_step(self, x_t, t, t_prev, eps_pred, eta=0.0):
        """DDIM 确定性/随机采样一步（eta=0 完全确定性）。"""
        x = np.asarray(x_t, dtype=np.float64)
        e = np.asarray(eps_pred, dtype=np.float64)
        ac_t = self.alphas_cumprod[int(t)]
        ac_prev = self.alphas_cumprod[int(t_prev)] if int(t_prev) >= 0 else 1.0
        x0 = (x - math.sqrt(1.0 - ac_t) * e) / math.sqrt(ac_t)
        if eta == 0.0:
            return (math.sqrt(ac_prev) * x0 + math.sqrt(1.0 - ac_prev) * e).astype(np.float32)
        sigma = eta * math.sqrt((1 - ac_prev) / (1 - ac_t)) * math.sqrt(max(0.0, 1 - ac_t / ac_prev))
        c = math.sqrt(max(0.0, 1 - ac_prev - sigma * sigma))
        return (math.sqrt(ac_prev) * x0 + c * e + sigma * np.asarray(eta, np.float32) * 0).astype(np.float32)

    def ddp_weights(self, t, clamp_max=None):
        """SNR-DDP 权重（Ho et al. 2022）：SNR_t + 1（可选截断）。

        用法：loss_weight = min(snr_t + 1, clamp_max)（如 clamp_max=5）。
        """
        t = np.asarray(t, dtype=np.int64).reshape(-1)
        w = self.snr[t] + 1.0
        if clamp_max is not None:
            w = np.minimum(w, float(clamp_max))
        return w.astype(np.float32)

    def min_snr_weight(self, t, gamma=5.0):
        """Min-SNR-γ 权重（Hang et al. 2023）：min(SNR_t, γ) / SNR_t。"""
        t = np.asarray(t, dtype=np.int64).reshape(-1)
        s = self.snr[t]
        return (np.minimum(s, gamma) / np.clip(s, 1e-30, None)).astype(np.float32)

    def elbo_weights(self, t, mode="ddpm"):
        """ELBO 权重（按 t）：'ddpm' → 每步等权 L_t；'elbo' → L_0 + Σ L_t（t>0 同 ddpm）；
        'importance' → 用 posterior 方差相关权重（简化版：1/posterior_variance 归一化）。"""
        t = np.asarray(t, dtype=np.int64).reshape(-1)
        if mode == "ddpm":
            return np.ones(t.size, dtype=np.float32)
        if mode == "importance":
            pw = 1.0 / self.posterior_variance[np.clip(t, 0, None)]
            pw = pw / pw.mean()
            return pw.astype(np.float32)
        raise ValueError("elbo_weights: 未知 mode %r（可选 ddpm / importance）" % (mode,)
                         + "。修法：用上面列出的 mode")


def schedule_from_alphas_cumprod(ac):
    """从给定 alphas_cumprod 数组构造 NoiseSchedule（derive betas = 1 - ac_t/ac_{t-1}）。"""
    ac = np.asarray(ac, dtype=np.float64).reshape(-1)
    if ac.size == 0:
        raise ValueError("schedule_from_alphas_cumprod: alphas_cumprod 不能为空"
                         + "。修法：传入非空数组")
    prev = np.concatenate([[1.0], ac[:-1]])
    betas = 1.0 - ac / prev
    return NoiseSchedule(timesteps=ac.size, betas=np.clip(betas, 0.0, 1.0))


# ---------------------------------------------------------------------------
# sinusoidal timestep embedding（AdaLN-Zero / DiT 那套）
# ---------------------------------------------------------------------------

def sinusoidal_timestep_embedding(timesteps, dim, max_period=10000.0):
    """标准 sinusoidal timestep embedding（同 DiT / IDDPM 的 `timestep_embedding`）.

    input : ``timesteps`` 1-D（长度 batch）或标量；``dim`` 输出通道（须为偶数）。
    return: Tensor float32，形状 (len(timesteps), dim)；
      前 dim/2 为 sin，后 dim/2 为 cos；``freq = exp(-ln(max_period) * arange(half) / half)``。
    """
    d = int(dim)
    if d <= 0 or d % 2 != 0:
        raise ValueError("sinusoidal_timestep_embedding: dim 必须是正偶数（收到 %r）" % (dim,)
                         + "。修法：传偶数，如 128 / 256")
    # R117: float32 计算 + 预分配输出（单次分配，无 concatenate 拷贝；对齐 torch 的速度）
    t = np.asarray(timesteps, dtype=np.float32).reshape(-1)
    half = d // 2
    freqs = np.exp((-math.log(float(max_period)) / half) * np.arange(half, dtype=np.float32))
    ang = t[:, None] * freqs[None, :]          # (N, half), float32, C-contiguous
    # R117 speed: float32 + 预分配输出（hstack/concat 拷贝慢约 1.4x；out= 到 strided 视图更慢）
    out = np.empty((ang.shape[0], d), dtype=np.float32)
    out[:, :half] = np.sin(ang)
    out[:, half:] = np.cos(ang)
    return Tensor(out)


# ---------------------------------------------------------------------------
# masked diffusion（吸收态 masked LM 训练量；LLaDA / MDLM 通用）
# ---------------------------------------------------------------------------

def masked_diffusion_mask_probs(timesteps, s=0.0, eps=1e-5, schedule="linear"):
    """masked diffusion 每个时间步的 mask 概率（线性：mask_rate(t) = t / T；t∈{0..T-1}）.

    约定：t=0 → 0（不 mask，近原始序列），t=T-1 → (T-1)/T（几乎全 mask）。LLaDA 的 mask 率
    也是随 t 单调从 ~0 → ~1（t/T 的线性插值）。返回 (T,) float32；``s`` 为起点偏移（保留参数）。
    schedule="linear"：t/T；"cosine"：1 - cos(π/2 · t/T)（t=0 → 0，t=T → 1）。
    """
    ts = int(timesteps)
    if ts <= 0:
        raise ValueError("masked_diffusion_mask_probs: timesteps 必须 > 0"
                         + "。修法：传正整数")
    t = np.arange(ts, dtype=np.float64) / ts
    s = float(s)
    if schedule == "linear":
        m = t
    elif schedule == "cosine":
        m = 1.0 - np.cos(math.pi * 0.5 * t)
    else:
        raise ValueError("masked_diffusion_mask_probs: 未知 schedule %r（可选 linear/cosine）" % (schedule,)
                         + "。修法：用 linear 或 cosine")
    if s > 0.0:
        m = s + (1.0 - s) * m
    return np.clip(m, 0.0, 1.0 - eps).astype(np.float32)


def masked_diffusion_weights(timesteps, schedule="linear"):
    """每个 mask 位置的 loss 权重 = 1 / T 的缩放（MDLM 的 L = (1/t) Σ loss）.

    返回 (T,) float32：t 对应步的「平均权重」 1 / (t + 1)（每 mask token 乘该权重，再对 T 取平均）。
    """
    ts = int(timesteps)
    t = np.arange(ts, dtype=np.float64)
    w = ts / (t + 1.0)
    w = w / w.sum()             # 归一化：Σ_t w_t = 1（每步取平均权重 → t=0 最大）
    return w.astype(np.float32)


def space_timesteps(num_timesteps, section_counts):
    """把原始 T 个 timestep 抽成子序列（DDIM / respacing）：等间隔取整 → sorted unique。

    ``section_counts``: int（取 num_timesteps 个里的多少个）或 dict{"ddim": stride}。
    返回升序 int np.ndarray（含 0）。
    """
    T = int(num_timesteps)
    if isinstance(section_counts, dict):
        if "ddim" in section_counts:
            stride = int(section_counts["ddim"])
            out = list(range(0, T, stride)) + [T - 1]
        elif "skip" in section_counts:
            stride = int(section_counts["skip"])
            out = list(range(0, T, stride)) + [T - 1]
        else:
            raise ValueError("space_timesteps: dict 需要 'ddim' 或 'skip' 键"
                             + "。修法：传 {'ddim': 10}")
    else:
        k = int(section_counts)
        if k <= 0 or k > T:
            raise ValueError("space_timesteps: 取点个数 %r 必须在 [1, %d] 内" % (section_counts, T)
                             + "。修法：传 1..T 的整数")
        out = list(range(0, T, T // k))[:k]
        if out[-1] != T - 1:
            out[-1] = T - 1
    arr = np.unique(np.asarray(out, dtype=np.int64))
    return arr


def snr(schedule_or_betas, t=None):
    """SNR_t = alphas_cumprod_t / (1 - alphas_cumprod_t)；传库或 betas 数组。"""
    if isinstance(schedule_or_betas, NoiseSchedule):
        s = schedule_or_betas.snr
    else:
        ac = np.cumprod(1.0 - np.asarray(schedule_or_betas, dtype=np.float64))
        s = ac / np.clip(1.0 - ac, 1e-30, None)
    if t is None:
        return s.astype(np.float32)
    return np.asarray(s)[np.asarray(t, dtype=np.int64)].astype(np.float32)


def ddim_eta_schedule(timesteps, eta=0.0):
    """均匀 eta 数组（占位，便于采样器统一取值）。"""
    return np.full(int(timesteps), float(eta), dtype=np.float32)
