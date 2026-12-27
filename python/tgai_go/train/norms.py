# -*- coding: utf-8 -*-
"""LayerNorm（与 torch.nn.LayerNorm 对齐）。

实现方式：**纯组合已有可微算子**，不新写内核：

    mu  = mean(x, -1)
    xc  = x - mu
    var = mean(xc * xc, -1)
    y   = xc * (1 / sqrt(var + eps)) * gamma + beta

因此只要 `mean(axis, keepdims=True)` / `sqrt` / 广播在设备上可用，它在 CPU 与 CUDA 上都能跑
（是否真的能在 CUDA 跑，由测试实测，不靠推断）。
"""
import numpy as np

from . import Tensor, _as_tensor, nn

__all__ = ["LayerNorm", "group_norm", "GroupNorm", "AdaLNZero", "apply_adaln_gate"]


class LayerNorm(nn.Module):
    """归一化最后一维（torch 语义：eps 加在方差上，含可学习的 gamma/beta）。

    R227：改成 `nn.Module` 子类（之前是普通 object）——否则挂在 Module 里时
    weight/bias **不会被注册**：`parameters()` 缺它们（训练时永远停在 gamma=1/beta=0），
    `state_dict()` 也不含它们、checkpoint 加载不回去。
    """

    def __init__(self, normalized_shape, eps=1e-5, elementwise_affine=True):
        super().__init__()
        dim = int(normalized_shape) if not isinstance(normalized_shape, (tuple, list)) \
            else int(np.prod(normalized_shape))
        self.normalized_shape = (dim,)
        self.eps = float(eps)
        self.elementwise_affine = bool(elementwise_affine)
        if self.elementwise_affine:
            self.weight = nn.Parameter(np.ones(dim, np.float32))
            self.bias = nn.Parameter(np.zeros(dim, np.float32))
        else:
            self.weight = None
            self.bias = None

    def forward(self, x):
        x = _as_tensor(x)
        if not len(x.shape):
            raise ValueError("LayerNorm 需要至少 1 维输入。修法：传 [..., dim] 形状的张量")
        dim = int(x.shape[-1])
        if dim != self.normalized_shape[0]:
            raise ValueError("LayerNorm 维度不匹配：权重是 %d，输入最后一维是 %d。修法：检查模型配置"
                             % (self.normalized_shape[0], dim))
        mu = x.mean(axis=-1, keepdims=True)
        xc = x - mu
        var = (xc * xc).mean(axis=-1, keepdims=True)
        # R227: 不用 `1.0 / tensor`（CUDA 上 __rtruediv__ 会把标量放 CPU → 混设备报错）；
        # 直接 xc / sqrt(var+eps)（Tensor/Tensor，CPU/CUDA 都安全，与 group_norm 一致）。
        y = xc / (var + float(self.eps)).sqrt()
        if self.elementwise_affine:
            y = y * self.weight + self.bias
        return y


def group_norm(x, num_groups, weight=None, bias=None, eps=1e-5):
    """PyTorch `F.group_norm` semantics, composed from existing differentiable ops.

    Input ``[N, C, *spatial]``; mean/variance are computed per sample over each
    group of ``C // num_groups`` channels (and all spatial positions), with the
    biased variance (divide by M, matching torch.nn.functional.group_norm).
    ``weight``/``bias`` are optional 1-D tensors of shape ``[C]`` (affine).

    No new kernel: reshape to ``[N*G, M]`` -> mean(axis=-1) -> normalize ->
    reshape back -> broadcast affine.  Works on CPU and CUDA wherever the used
    tensor ops work (same composition approach as LayerNorm).
    """
    x = _as_tensor(x)
    g = int(num_groups)
    if g <= 0:
        raise ValueError("group_norm: num_groups 必须 > 0，收到 %d" % g)
    if len(x.shape) < 2:
        raise ValueError("group_norm 需要至少 2 维输入 [N, C, ...]，收到 shape=%s" % (x.shape,))
    N, C = int(x.shape[0]), int(x.shape[1])
    if C <= 0 or C % g != 0:
        raise ValueError("group_norm: C=%d 不能被 num_groups=%d 整除" % (C, g))
    if weight is not None:
        weight = _as_tensor(weight)
        if len(weight.shape) != 1 or int(weight.shape[0]) != C:
            raise ValueError("group_norm: weight 应为 [%d]，收到 shape=%s" % (C, weight.shape))
    if bias is not None:
        bias = _as_tensor(bias)
        if len(bias.shape) != 1 or int(bias.shape[0]) != C:
            raise ValueError("group_norm: bias 应为 [%d]，收到 shape=%s" % (C, bias.shape))
    spatial = tuple(int(s) for s in x.shape[2:])
    m = (C // g) * int(np.prod(spatial, dtype=np.int64))
    shape_back = (N, C) + spatial
    xg = x.reshape(N * g, m)
    mu = xg.mean(axis=-1, keepdims=True)
    xc = xg - mu
    var = (xc * xc).mean(axis=-1, keepdims=True)
    y = (xc / (var + float(eps)).sqrt()).reshape(shape_back)
    if weight is not None:
        # broadcast [C] over (N, C, *spatial): reshape to [1, C, 1, ...]
        wshape = (1, C) + (1,) * len(spatial)
        y = y * weight.reshape(wshape)
    if bias is not None:
        bshape = (1, C) + (1,) * len(spatial)
        y = y + bias.reshape(bshape)
    return y


class GroupNorm(nn.Module):
    """`torch.nn.GroupNorm` equivalent (composed from existing ops; see group_norm)."""

    def __init__(self, num_groups, num_channels, eps=1e-5, affine=True):
        super().__init__()
        self.num_groups = int(num_groups)
        self.num_channels = int(num_channels)
        if self.num_groups <= 0:
            raise ValueError("GroupNorm: num_groups 必须 > 0")
        if self.num_channels <= 0:
            raise ValueError("GroupNorm: num_channels 必须 > 0")
        if self.num_channels % self.num_groups != 0:
            raise ValueError("GroupNorm: num_channels (%d) 必须能被 num_groups (%d) 整除"
                             % (self.num_channels, self.num_groups))
        self.eps = float(eps)
        self.affine = bool(affine)
        if self.affine:
            self.weight = nn.Parameter(np.ones(self.num_channels, np.float32))
            self.bias = nn.Parameter(np.zeros(self.num_channels, np.float32))
        else:
            self.weight = None
            self.bias = None

    def parameters(self):
        return [p for p in (self.weight, self.bias) if p is not None]

    def forward(self, x):
        return group_norm(x, self.num_groups, self.weight, self.bias, self.eps)


class AdaLNZero(nn.Module):
    """Adaptive LayerNorm modulation (DiT adaLN-Zero style), composed from ORV ops.

    ``m = cond @ W^T + b`` → [shift, scale, gate] (each [..., d_model]);
    ``mod = LayerNorm(x, eps, affine=False) * (1 + scale) + shift``.
    With ``zero_init=True`` W,b are zero: gate=0 and mod=LayerNorm(x), so a
    residual block ``x + gate * block(mod)`` starts as identity.

    Caller applies the gate, e.g. ``x + gate * attn(mod)`` (see apply_adaln_gate).
    Uses unconditional LayerNorm (no affine gamma/beta) + one Linear(d_model,3*d_model).
    """

    def __init__(self, d_model, eps=1e-6, zero_init=True):
        super().__init__()
        self.d_model = int(d_model)
        if self.d_model < 1:
            raise ValueError("AdaLNZero d_model 必须 > 0")
        self.eps = float(eps)
        self.norm = LayerNorm(self.d_model, eps=self.eps, elementwise_affine=False)
        self.mod = nn.Linear(self.d_model, 3 * self.d_model)
        if zero_init:
            self.mod.weight.data[...] = 0.0
            self.mod.bias.data[...] = 0.0

    def parameters(self):
        return list(self.mod.parameters())

    def forward(self, x, cond):
        x = _as_tensor(x); cond = _as_tensor(cond)
        if int(x.shape[-1]) != self.d_model:
            raise ValueError("AdaLNZero x 最后一维 %d != d_model %d"
                             % (int(x.shape[-1]), self.d_model))
        if int(cond.shape[-1]) != self.d_model:
            raise ValueError("AdaLNZero cond 最后一维 %d != d_model %d"
                             % (int(cond.shape[-1]), self.d_model))
        h = self.norm(x)
        m = self.mod(cond)
        lead = list(m.shape[:-1])
        flat = m.reshape(-1, 3 * self.d_model)
        shift = flat[:, :self.d_model].reshape(lead + [self.d_model])
        scale = flat[:, self.d_model:2 * self.d_model].reshape(lead + [self.d_model])
        gate = flat[:, 2 * self.d_model:].reshape(lead + [self.d_model])
        return h * (1.0 + scale) + shift, gate


def apply_adaln_gate(residual, update, gate):
    """Residual gate for adaLN-Zero: ``residual + gate * update``."""
    return _as_tensor(residual) + _as_tensor(gate) * _as_tensor(update)
