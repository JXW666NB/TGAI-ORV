# -*- coding: utf-8 -*-
"""通用 MoE 专家负载平衡工具（与具体模型/训练器无关）。

三块能力（PyTorch 参考：`model_v3.py::MoEv3` / `train_v3.py::Trainer`）：

1. 路由后的偏置更新（bias **只影响 top-k 选择**，不进梯度；所有状态放主机侧）：
   · ``quantile_bias_update``：K3 Quantile Balancing（sigmoid 亲和度 + 每步 bias）
   · ``sign_bias_update``：DeepSeek aux-loss-free 符号式更新
     （``b -= gamma * sign(usage - k/E)``，clamp ±1）
   · ``update_bias``：按 ``state`` / ``balance`` 分派
2. ``aux_terms``：MoE 路由辅助损失（router z-loss + 互补序列均衡项），
   权重分别为 ``moe_router_z_loss`` / ``moe_aux_alpha``。
3. ``resolve_coef``：系数解析（配置优先，环境变量兜底，默认 0；负数/非数字报错）。

调用约定：
  · 训练前向把本步 ``usage``（sign）或 ``scores``（quantile）写进含
    ``{"bias": {layer: ndarray}, "usage"/"scores": {layer: ndarray}}`` 的 state；
  · 在 ``optimizer.step()`` **之后** 调用 ``update_bias``，新 bias 下一步生效
    （与参考训练器 ``Trainer.optim_step`` 顺序一致）。
"""
from __future__ import annotations

import os

import numpy as np

__all__ = [
    "resolve_coef", "usage_from_eids", "quantile_bias_update",
    "sign_bias_update", "update_bias", "aux_terms",
]


def resolve_coef(cfg, key, env_name=None, default=0.0):
    """解析一个非负浮点系数：cfg[key] → 环境变量 → default。

    不允许 NaN/Inf/负数（直接抛 ValueError，不静默当 0——"以为开了其实没开"最危险）。
    ``cfg`` 可以是 dict 或带属性的对象；缺失/None 视为没设置。
    """
    raw = None
    where = key
    if cfg is not None:
        if isinstance(cfg, dict):
            raw = cfg.get(key)
        else:
            raw = getattr(cfg, key, None)
    if raw is None and env_name:
        raw = os.environ.get(env_name, "")
        where = env_name
    if raw is None or raw == "":
        return float(default)
    try:
        v = float(raw)
    except (TypeError, ValueError):
        raise ValueError("%s=%r 不是数字。修法：传浮点数（如 0.0001），或删掉该项"
                         % (where, raw))
    if not np.isfinite(v) or v < 0:
        raise ValueError("%s=%r 必须是非负有限数。修法：传 >=0 的浮点数" % (where, raw))
    return v


def usage_from_eids(eids, n_tokens, n_experts):
    """由本步选中的专家下标（N,k）算每专家使用率（长度 E，和为 k）。

    与 PyTorch 参考 ``MoEv3.forward`` 中
    ``onehot = F.one_hot(topi, E).float().sum(dim=1); usage = onehot.mean(0)`` 一致：
    每个 token 的 k 个槽各计一次，再除以 token 数 N。
    """
    e = np.asarray(eids).reshape(-1).astype(np.int64)
    cnt = np.bincount(e, minlength=int(n_experts))
    return (cnt.astype(np.float32) / float(max(1, int(n_tokens))))


def quantile_bias_update(scores, bias, top_k, n_experts=None):
    """K3 Quantile Balancing 的偏置更新（``MoEv3.update_bias`` quantile 分支）。

    逐行对齐参考实现：
        s    = 本步 sigmoid 亲和度 (N,E)
        sel  = s + b（用旧 b 做选择，因果性）
        kk   = min(k+1, E)
        alpha= topk(sel, kk) 第 kk 名（token 侧门槛，省一次分位数）
        r    = alpha[:,None] - s
        b_hat= -quantile_{1-k/E}(r, dim=0)
        b    = b_hat - mean(b_hat)

    分位数在主机侧 numpy 计算（``np.quantile(method="linear")`` 与
    ``torch.quantile`` 默认 linear 定义相同）。
    """
    s = np.asarray(scores, np.float32)
    if s.ndim != 2:
        raise ValueError("scores 形状应为 (N,E)，收到 %s" % (s.shape,))
    E = int(s.shape[1]) if n_experts is None else int(n_experts)
    k = int(top_k)
    if k < 1 or k > E:
        raise ValueError("top_k=%d 非法（E=%d）" % (k, E))
    b = (np.zeros(E, np.float32) if bias is None
         else np.asarray(bias, np.float32).reshape(E))
    kk = min(k + 1, E)
    q = 1.0 - float(k) / float(E)
    sel = s + b.reshape(1, E)
    # 第 kk 大的值：-sel 的第 kk 小（partition O(N·E)，不排序）
    alpha = -np.partition(-sel, kk - 1, axis=1)[:, kk - 1]
    r = alpha[:, None] - s
    b_hat = -np.quantile(r, q, axis=0)
    b_hat = b_hat - b_hat.mean()
    return np.asarray(b_hat, np.float32)


def sign_bias_update(bias, usage, top_k, n_experts=None, gamma=1e-3, clamp=1.0):
    """DeepSeek aux-loss-free 的符号式偏置更新（``MoEv3.update_bias`` sign 分支）。

        target = top_k / E
        b <- clamp(b - gamma * sign(usage - target), -clamp, clamp)

    usage 期望是每个 token 的 k 个槽计数 / N（和为 k，见 ``usage_from_eids``）。
    """
    u = np.asarray(usage, np.float32).reshape(-1)
    E = len(u) if n_experts is None else int(n_experts)
    if len(u) != E:
        raise ValueError("usage 长度 %d 与 n_experts=%d 不一致" % (len(u), E))
    b = (np.zeros(E, np.float32) if bias is None
         else np.asarray(bias, np.float32).reshape(E).copy())
    ideal = float(int(top_k)) / float(E)
    b = b - float(gamma) * np.sign(u - ideal)
    if clamp is not None and float(clamp) > 0:
        c = float(clamp)
        b = np.clip(b, -c, c)
    return b.astype(np.float32)


def update_bias(state, balance="sign", top_k=2, n_experts=None, bias_lr=1e-3,
                clamp=1.0):
    """按 ``balance`` 分派更新 ``state["bias"]``；返回更新的层数。

    ``state`` 形如 ``{"bias": {layer: arr}, "usage": {layer: arr},
    "scores": {layer: arr}}``（key 可以是层号/int 或任意可哈希名）。
    ``balance="quantile"`` 读 ``scores``；``balance="sign"`` 读 ``usage``；
    其它值抛 ValueError（不静默跳过）。
    """
    if state is None:
        return 0
    if balance == "quantile":
        scores = state.get("scores") or {}
        if not scores:
            return 0
        bias = state.setdefault("bias", {})
        for i, s in scores.items():
            E = int(np.asarray(s).shape[1]) if n_experts is None else int(n_experts)
            bias[i] = quantile_bias_update(s, bias.get(i), top_k, E)
        return len(scores)
    if balance == "sign":
        usage = state.get("usage") or {}
        if not usage:
            return 0
        bias = state.setdefault("bias", {})
        for i, u in usage.items():
            E = len(np.asarray(u).reshape(-1)) if n_experts is None else int(n_experts)
            bias[i] = sign_bias_update(bias.get(i), u, top_k, E,
                                       gamma=bias_lr, clamp=clamp)
        return len(usage)
    raise ValueError("未知 balance=%r（支持 'sign' / 'quantile'）" % (balance,))


def aux_terms(router_logits, affinity, eids, n_experts, top_k, n_tokens,
              z_coef=0.0, aux_coef=0.0):
    """MoE 辅助损失项（与 PyTorch 参考 ``MoEv3.aux_loss`` 同式），返回张量列表。

        z   = (logsumexp(router_logits, -1) ** 2).mean()
        f   = (E / (top_k*N)) * count_per_expert   （无梯度）
        P   = affinity.mean(0)                     （有梯度）
        aux = z_coef * z + aux_coef * (f*P).sum()

    ``router_logits`` 仅在 ``z_coef != 0`` 时需要；``affinity`` 是路由亲和度
    （sign 模式为全专家 softmax，quantile 模式为 sigmoid），``eids`` 为主机侧
    选中下标 (N,k)。系数为 0 的项不计算（直接返回空列表/省略）。
    """
    terms = []
    if z_coef:
        if router_logits is None:
            raise ValueError("z_coef=%r 但 router_logits=None" % (z_coef,))
        import tgai_go.train as T
        # x_j - log_softmax_j == lse（对每列成立）⇒ 不必写新 logsumexp 内核
        _lp = T.functional.log_softmax(router_logits, axis=-1)
        _lse = (router_logits - _lp).sum(axis=-1) / float(int(n_experts))
        terms.append((_lse * _lse).mean() * float(z_coef))
    if aux_coef:
        import tgai_go.train as T
        _cnt = np.bincount(np.asarray(eids).reshape(-1),
                           minlength=int(n_experts)).astype(np.float32)
        _f = T.tensor((float(int(n_experts)) /
                       float(int(top_k) * int(n_tokens))) * _cnt)
        _P = affinity.sum(axis=0) * (1.0 / float(int(n_tokens)))
        terms.append((_f * _P).sum() * float(aux_coef))
    return terms

