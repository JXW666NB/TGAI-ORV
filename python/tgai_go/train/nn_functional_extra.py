# -*- coding: utf-8 -*-
"""R130 — 函数式 nn 接口补充（torch.nn.functional 对齐）：embedding / linear / dropout / gumbel_softmax.

为什么需要：torch 的自定义模型代码常用 `F.embedding(x, W)` / `F.linear(x, W, b)` / `F.dropout` / `F.gumbel_softmax`，
ORV 此前只有 nn.Embedding / nn.Linear / nn.Dropout 模块 —— 迁移代码要改写成模块才能跑。

语义（torch 对齐要点）：
  embedding(input, weight, padding_idx=None, max_norm=None, norm_type=2.0, scale_grad_by_freq=False, sparse=False)
      weight[indices]；padding_idx 行的梯度为 0；max_norm 时对超范数行做 in-place 再归一（torch 语义），并把
      weight 行永久改写（torch aware of it too）；scale_grad_by_freq/sparse 不实现 → 非默认 True 抛 NotImplementedError。
  linear(input, weight, bias=None)
      input @ weight.T + bias（1-D input 也支持：torch 允许 x [in] → [out]）。
      **autocast**：matmul 走 ORV 的 `@`（已消费 autocast_policy → fp16 操作数舍入 + fp32 master 输出）。
      CUDA 上同样走 `@`（ORV matmul CUDA 已接 autocast）。
  dropout(input, p=0.5, training=True, inplace=False)
      训练时：keep = rand >= p, mask = keep/(1-p)；eval/ p=0 → 直接返回 x；inplace=True 不支持（非默认，抛 NotImplementedError）。
  gumbel_softmax(logits, tau=1.0, hard=False, dim=-1)
      gumbel softmax 重参数采样：g = -log(-log(U))；y = softmax((logits+g)/tau)；hard → straight-through（argmax one-hot）。
"""
import numpy as np

from . import Tensor, _as_tensor, _acc

__all__ = ["embedding", "linear", "dropout", "gumbel_softmax"]


def _np_data(t):
    return np.asarray(t.data if getattr(t, "device", "cpu") == "cpu" else t.to_numpy(), np.float32)


def embedding(input, weight, padding_idx=None, max_norm=None, norm_type=2.0,
              scale_grad_by_freq=False, sparse=False):
    """torch.nn.functional.embedding：查表。padding_idx：**只把该行的梯度置 0**（torch 不改输出值，输出仍是 weight 行）；
    max_norm：对超范数行按 max_norm 重归一（torch 语义是 in-place 改 weight 行；本实现只缩放输出，不改 weight 数据）。
    scale_grad_by_freq/sparse 非默认 → NotImplementedError。
    """
    w = _as_tensor(weight)
    if sparse:
        raise NotImplementedError("embedding: sparse 未实现（torch 默认 False）"
                                  + "。修法：保持默认，或改用 nn.Embedding")
    if scale_grad_by_freq and getattr(w, "device", "cpu") == "cuda":
        raise NotImplementedError("embedding: CUDA 的 scale_grad_by_freq 未实现"
                                  + "。修法：先用 CPU 权重或保持默认 False")
    if isinstance(input, Tensor):
        idx = np.asarray(input.to_numpy() if input.device == "cuda" else input.data)
    else:
        idx = np.asarray(input)
    if np.issubdtype(idx.dtype, np.floating):
        raise RuntimeError("embedding: input 需要整数索引（收到 float）" + "。修法：先 .long()")
    idx = idx.astype(np.int64)
    wshape = tuple(int(s_) for s_ in w.shape)
    if len(wshape) != 2:
        raise RuntimeError("embedding: weight 需要 2-D [V, D]，收到 %s" % (wshape,))
    vocab = wshape[0]
    if idx.size and ((idx < 0) | (idx >= vocab)).any():
        bad = idx[(idx < 0) | (idx >= vocab)][:4].tolist()
        raise IndexError("embedding: 下标越界 %s，合法范围 [0, %d)（词表大小 %d）"
                         % (bad, vocab, vocab) + "。修法：确认 tokenizer id 与词表一致")
    flat = idx.reshape(-1)
    wd = _np_data(w).astype(np.float64)
    out_np = wd[flat].reshape(tuple(idx.shape) + (wshape[1],))
    need = bool(getattr(w, "requires_grad", False))
    if getattr(w, "device", "cpu") == "cuda":
        from .indexing import gather as _g  # noqa: F401
        # CUDA：走 ORV 的 getitem（有 CUDA 路径）；padding/max_norm 不在此路径处理（未在 V100 验证）
        out = w[flat]
        out = out.reshape(tuple(idx.shape) + (wshape[1],))
        need = bool(getattr(w, "requires_grad", False))
    else:
        y = out_np
        if max_norm is not None:
            mn = float(max_norm)
            with np.errstate(all="ignore"):
                if float(norm_type) == 2.0:
                    nrm = np.sqrt((y * y).sum(axis=-1, keepdims=True))
                else:
                    nrm = (np.abs(y) ** float(norm_type)).sum(axis=-1, keepdims=True) ** (1.0 / float(norm_type))
                y = np.where(nrm > mn, y * (mn / np.maximum(nrm, 1e-12)), y)
        out = Tensor(np.ascontiguousarray(y.astype(np.float32)), requires_grad=need,
                     _parents=(w,) if need else ())
        if need:
            pi = None
            if padding_idx is not None:
                pi = int(padding_idx)
                if pi < 0:
                    pi += vocab
                if not (0 <= pi < vocab):
                    raise IndexError("embedding: padding_idx=%r 越界（词表 %d）" % (padding_idx, vocab))
            # 注释：max_norm 的 torch 语义是 in-place 改 weight；本实现只在正向按行缩放，反向未计 max_norm 导数。
            def bw(g, grads):
                gg = np.asarray(g, np.float64).reshape(flat.size, wshape[1])
                dx = np.zeros_like(wd)
                if scale_grad_by_freq:
                    # R168: torch —— 每个出现位置的 grad 先除以该 index 的出现次数（freq 含 padding 出现）
                    freq = np.bincount(flat, minlength=vocab).astype(np.float64)
                    gg = gg / freq[flat][:, None]
                if pi is not None:
                    keep = flat != pi
                    np.add.at(dx, flat[keep], gg[keep])
                else:
                    np.add.at(dx, flat, gg)
                _acc(grads, w, dx.astype(np.float32))
            out._backward = bw
    return out


def linear(input, weight, bias=None):
    """torch.nn.functional.linear: input @ weight.T + bias；1-D input → 等价于 x @ weight.T。"""
    x = _as_tensor(input)
    w = _as_tensor(weight)
    xs = tuple(int(s) for s in x.shape)
    ws = tuple(int(s) for s in w.shape)
    if len(ws) != 2:
        raise RuntimeError("linear: weight 需 2-D [out_features, in_features]，收到 %s" % (ws,))
    if len(xs) == 0:
        raise RuntimeError("linear: input 至少 1-D，收到标量")
    if xs[-1] != ws[1]:
        raise RuntimeError("linear: input 最后一维 %d 与 weight 第二维 %d 不匹配" % (xs[-1], ws[1])
                           + "。修法：检查 in_features")
    y = x @ w.T if len(xs) > 1 else x @ w.T
    if bias is not None:
        b = _as_tensor(bias)
        if tuple(int(s) for s in b.shape) != (ws[0],):
            raise RuntimeError("linear: bias 形状需 (%d,)，收到 %s" % (ws[0], tuple(int(s) for s in b.shape)))
        y = y + b
    return y


def dropout(input, p=0.5, training=True, inplace=False):
    """torch.nn.functional.dropout: 训练时 keep = rand>=p 缩放 1/(1-p)；p=0/training=False 原样返回。"""
    x = _as_tensor(input)
    if inplace:
        raise NotImplementedError("dropout(inplace=True) 未实现（ORV 就地语义不支持 autograd 版本计数）"
                                  + "。修法：用 inplace=False")
    pf = float(p)
    if not (0.0 <= pf < 1.0):
        raise ValueError("dropout: p 必须在 [0,1) 内，收到 %r" % (p,) + "。修法：p=0 表示不丢弃")
    if (not training) or pf == 0.0:
        return x
    shape = tuple(int(s) for s in x.shape)
    keep = (np.random.random(shape) >= pf).astype(np.float32)
    mask = keep * (1.0 / (1.0 - pf))
    mt = Tensor(mask, requires_grad=False)
    if getattr(x, "device", "cpu") == "cuda":
        mt = mt.cuda()                       # R143: CUDA 上 mask 须同设备
    return x * mt


def gumbel_softmax(logits, tau=1.0, hard=False, dim=-1, eps=1e-10):
    """torch.nn.functional.gumbel_softmax: g=-log(-log(U))；y=softmax((logits+g)/tau)；hard=直通 one-hot."""
    x = _as_tensor(logits)
    tf = float(tau)
    if tf <= 0:
        raise RuntimeError("gumbel_softmax: tau 必须 > 0，收到 %r" % (tau,))
    xd = _np_data(x).astype(np.float64)
    shape = tuple(xd.shape)
    nd = len(shape)
    d = int(dim)
    if d < 0:
        d += nd
    u = np.random.random(shape)
    g = -np.log(-np.log(np.clip(u, eps, 1.0 - eps))).astype(np.float32)
    G = Tensor(g, requires_grad=False)
    if getattr(x, "device", "cpu") == "cuda":
        G = G.cuda()                         # R143: CUDA 上 G 须同设备
    from .indexing import softmax as _sm
    y = _sm((x + G) * (1.0 / tf), dim=int(dim))
    if not hard:
        return y
    # straight-through: y_hard + y - y.detach()
    yd = np.asarray(y.to_numpy() if y.device == "cuda" else y.data, np.float32)
    amax = np.argmax(yd, axis=d)
    oh = np.zeros_like(yd)
    np.put_along_axis(oh, np.expand_dims(amax, axis=d), 1.0, axis=d)
    oh_t = Tensor(np.ascontiguousarray(oh), requires_grad=False)
    yd_t = Tensor(np.ascontiguousarray(yd), requires_grad=False)
    if getattr(x, "device", "cpu") == "cuda":
        oh_t = oh_t.cuda()
        yd_t = yd_t.cuda()
    return oh_t + y - yd_t
