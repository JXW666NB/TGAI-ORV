# -*- coding: utf-8 -*-
"""PyTorch 兼容算子层（第一批）。

为什么单独一个模块而不是改 `__init__.py`：
  * 不碰核心文件，回归风险最小（改核心必须跑 GPU doctor，而本机没有 GPU）；
  * 每个算子都**只由已有 Tensor 算子组合**，所以 CUDA/CPU 都能用；
  * 名字、语义、参数顺序尽量与 PyTorch 一致，方便直接 `from tgai_go.train import nn_ops`。

约定：与 `torch.nn.functional` 同名同义（`x @ W.T + b` 这种细节严格对齐）。
每个函数都在 `tests/test_nn_ops.py` 里与 PyTorch 做数值对齐。

已知边界（写在这里，不藏）：
  * `embedding` / `gather` 目前用 numpy 查表实现，**不支持反向**（没有 gather 内核）。
    这是 Tier-1 待攻破项，训练要用必须补内核。
  * `gelu` 只实现 tanh 近似（精确版需要 erf，我们还没有）。
"""
import numpy as np

from . import Tensor, _acc
from . import tensor as _tensor


def _ones_like(x):
    return x * 0.0 + 1.0


def rsqrt(x):
    """1/sqrt(x)，与 torch.rsqrt 一致（负数会产生 nan，不带断言）。"""
    return _ones_like(x) / x.sqrt()


def pow(x, p):
    """幂。p 为整数时用连乘（保号正确）；非整数只对 x>0 有定义，用 exp/log 实现。"""
    if isinstance(p, (int, float)) and float(p).is_integer():
        n = int(abs(p))
        out = _ones_like(x)
        base = x if p >= 0 else _ones_like(x) / x
        for _ in range(n):
            out = out * base
        return out
    return (x.log() * float(p)).exp()


def sigmoid(x):
    """1/(1+exp(-x))。

    Round 30: CUDA 上直接走 raw kernels（accurate div = PyTorch true division）并
    使用 PyTorch native sigmoid_backward 公式 `((grad * (1 - y)) * y)`；旧组合式
    `x*(y**-1)` 的反向与 PyTorch 差 1 ulp（sigmoid fwd 已逐位）。
    """
    if getattr(x, "device", None) == "cuda":
        import tgai_go.train as T
        rt = T._cuda()
        xg = x._gpu
        ones_t = _ones_like(x)
        ones_g = ones_t._gpu
        ex = rt.exp(rt.scale(xg, -1.0))
        den = rt.add(ones_g, ex)
        yg = rt.div(ones_g, den)
        need = bool(x.requires_grad)
        out = T.Tensor._from_gpu(yg, requires_grad=need,
                                 _parents=(x,) if need else ())
        if not need:
            return out

        def bw(g, grads):
            # PyTorch sigmoid_backward_kernel_cuda (float):
            #   a * (1. - b) * b   (left-assoc: (a*(1-b))*b)
            one_minus = rt.add(ones_g, rt.scale(yg, -1.0))
            dx = rt.mul(rt.mul(g, one_minus), yg)
            T._acc(grads, x, dx)

        out._backward = bw
        return out
    return _ones_like(x) / (_ones_like(x) + (-x).exp())


def tanh(x):
    """tanh(x) = 2*sigmoid(2x) - 1。"""
    return sigmoid(x * 2.0) * 2.0 - 1.0


def gelu(x, approximate="none"):
    """GELU，与 torch.nn.functional.gelu 默认语义一致（R105 起）。

    approximate="none"（默认，与 torch 默认一致）→ 精确 erf 版（R105 新增 erf 原语）；
    approximate="tanh" → tanh 近似（旧行为，保留以兼容旧调用）。
    """
    ap = "none" if approximate is None else str(approximate).lower()
    if ap == "none":
        from .elementwise_math import gelu_exact
        return gelu_exact(x)
    if ap == "tanh":
        c = float(np.sqrt(2.0 / np.pi))
        inner = (x + (x * x * x) * 0.044715) * c
        return x * 0.5 * (_ones_like(x) + tanh(inner))
    raise ValueError(
        "gelu: approximate 只能是 'none' 或 'tanh'（收到 %r）" % (approximate,)
        + "。修法：approximate='none'（精确）或 approximate='tanh'（近似）")


def linear(x, weight, bias=None):
    """y = x @ weight.T + bias —— 与 torch.nn.functional.linear 一致（weight 是 [out, in]）。"""
    if weight.ndim != 2:
        raise ValueError(
            "linear: shape 不符 —— weight 必须是 2 维 [out, in]，实际 %s。"
            "修法：Parameter 的初始形状写错了（例如少了一维），"
            "或把一维 bias 当成 weight 传进来" % (tuple(getattr(weight, "shape", ())),))
    if x.shape[-1] != weight.shape[1]:
        raise ValueError(
            "linear: 形状不匹配 —— x 最后一维 %d，weight 的 in_features %d。"
            "修法：weight 应为 [out, in]，或把 x 转成 last-dim=in_features"
            % (x.shape[-1], weight.shape[1]))
    y = x @ weight.T
    if bias is not None:
        y = y + bias
    return y


def rms_norm(x, weight, eps=1e-6):
    """x / sqrt(mean(x^2)+eps) * weight —— 与 torch.nn.functional.rms_norm 一致。"""
    d_w = int(weight.numel() if hasattr(weight, "numel") else weight.size)
    d_x = int(x.shape[-1]) if getattr(x, "ndim", 0) else 0
    if d_x != d_w:
        raise ValueError(
            "rms_norm: 形状不匹配 —— x 最后一维 %d，weight 长度 %d（x.shape=%s）。"
            "修法：RMSNorm 归一化的是**最后一维**；Qwen3 的 q_norm/k_norm 归一化 head_dim"
            "（如 128），不是 hidden（如 1024）"
            % (d_x, d_w, tuple(getattr(x, "shape", ()))))
    s = (x * x).mean(-1, keepdim=True)
    d = (s + eps).sqrt()
    return (x / d) * weight


def layer_norm(x, weight=None, bias=None, eps=1e-5):
    """(x-mean)/sqrt(var+eps)*w + b，var 用有偏估计（与 torch 默认一致）。"""
    mu = x.mean(-1, keepdim=True)
    xc = x - mu
    var = (xc * xc).mean(-1, keepdim=True)
    out = xc / (var + eps).sqrt()
    if weight is not None:
        out = out * weight
    if bias is not None:
        out = out + bias
    return out


def embedding(weight, ids):
    """查表。⚠ 目前走 numpy，**不支持反向**（Tier-1 待补 gather 内核）。"""
    w = np.asarray(weight.to_numpy(), dtype=np.float32)
    idx = np.asarray(ids, dtype=np.int64)
    if idx.size and (idx.min() < 0 or idx.max() >= w.shape[0]):
        raise ValueError(
            "embedding: 索引越界 —— ids 范围 [%d, %d]，词表大小 %d。"
            "修法：检查 tokenizer 的 vocab 上限与 special token id"
            % (int(idx.min()), int(idx.max()), w.shape[0]))
    out = Tensor(w[idx], requires_grad=weight.requires_grad, _parents=(weight,))

    def bw(g, grads):
        if not weight.requires_grad:
            return
        gg = np.asarray(g, np.float32).reshape(-1, w.shape[1])
        dw = np.zeros_like(w, dtype=np.float32)
        np.add.at(dw, idx.reshape(-1), gg)      # 同一行被多次引用时梯度累加
        _acc(grads, weight, dw)

    out._backward = bw
    return out


def stack(xs, dim=0):
    """沿新维度拼接（与 torch.stack 一致）。"""
    xs = list(xs)
    if not xs:
        raise ValueError("stack: 输入为空" + "。修法：至少传入一个张量")
    shp = xs[0].shape
    for x in xs:
        if x.shape != shp:
            raise ValueError("stack: 形状不一致 %s vs %s。修法：先用 reshape 对齐再 stack"
                             % (shp, x.shape))
    nd = len(shp)
    if dim < 0:
        dim += nd + 1
    parts = []
    for x in xs:
        newshape = list(shp[:dim]) + [1] + list(shp[dim:])
        parts.append(x.reshape(*newshape))
    from . import cat
    return cat(parts, dim=dim)


def split(x, sizes, dim=0):
    """按尺寸切分，返回 list（与 torch.split 一致；sizes 可为 int 或 list）。"""
    n = x.shape[dim]
    if isinstance(sizes, int):
        sizes = [sizes] * (n // sizes) + ([n % sizes] if n % sizes else [])
    out, start = [], 0
    for s in sizes:
        idx = [slice(None)] * len(x.shape)
        idx[dim] = slice(start, start + s)
        out.append(x[tuple(idx)])
        start += s
    return out


def triu(x, diagonal=0):
    """上三角（其余置 0）。用掩码乘法实现，保 autograd。"""
    n, m = x.shape[-1], x.shape[-2] if len(x.shape) > 1 else x.shape[-1]
    rows, cols = np.triu_indices(m, k=diagonal)
    mask = np.zeros((m, n), dtype=np.float32)
    mask[rows, cols] = 1.0
    return x * _tensor(mask)


def where(cond, a, b):
    """torch.where(cond, a, b)。cond 需为 0/1 张量（我们还没有 bool dtype）。"""
    m = cond
    return a * m + b * (_ones_like(m) - m)


def clip_grad_norm_(params, max_norm, defer_scale=False):
    """梯度 L2 范数裁剪（与 torch.nn.utils.clip_grad_norm_ 一致），返回裁剪前总范数。

    `defer_scale=True`（**可选的新契约**）：当所有梯度都在 CUDA 上时**不做物理缩放**，
    返回 `(norm, scale)` —— 由优化器内核在读梯度时乘 `scale`。目的：省掉裁剪那一趟
    对 6.8 GB 梯度的 读+写。`defer_scale=False`（默认）保持旧行为：物理缩放、返回 float，
    老调用方不受影响。
    注意：一旦无法 defer（有 CPU 梯度 / 没有可用的设备端路径），本函数仍会**物理缩放**，
    此时返回 `(norm, 1.0)`，调用方按 1.0 传给优化器才不会重复缩放。

    性能要点（踩过）：最初对每个参数都 `g.to_numpy()` 求范数 —— CUDA 上等于
    **291 次 D2H + 全同步**，实测把 0.3 s/step 拖到 **7.8 s/step（25×）**。
    现在 CUDA 张量走**一次多张量内核**（`sumsq_multi_sharded`，2026-11-19/20 两轮优化）
    在设备端累加平方和，最后只读一个标量；缩放用 `scale_inplace` 原地做。
    CPU 张量（numpy 梯度）走原来的路径。

    ⚠️ 历史（别照抄成现状）：更早用过逐张量的 `sumsq_sequential` —— 那是**单线程**归约，
    1.36 亿元素的嵌入梯度实测要 7.6 s，且 fp32 累积误差高达 60%。这条路径现在**不再**用于裁剪，
    只保留给"与 numpy 逐位对齐"的 parity 场合。

    走 `sumsq_parallel`（两段并行归约）：1.36 亿元素的嵌入梯度实测 **2.7 ms**，
    而单线程版要 **7.6 s**（2850×），且单线程版在 float32 下累积误差高达 60%。

    背景：加这个内核时曾在 A10 上 `cuModuleLoadData` 报 rc=222 —— 根因不是内核本身，
    而是 **NVRTC(12.8) 产 PTX 8.7、驱动(12.4) 只支持 8.4**；基线能跑只因驱动 JIT 缓存。
    引擎已改为**优先加载 cubin**（SASS 不经 JIT），该问题一并消失。
    """
    rt = None
    try:
        from . import _cuda as _get_cuda
        rt = _get_cuda()
    except Exception:                     # noqa: BLE001 - CPU/无后端时退化为 numpy
        rt = None

    use_dev = False
    total = 0.0
    if rt is not None:
        # ★ 2026-11-19：改成**一次多张量 kernel** 求所有参数的平方和。
        #   原来是"每参数 sumsq_parallel（2 次发射）+ add" —— 321 个参数约 640 次发射，
        #   实测占 45.7 ms/步（其中 n=1 的 ewise_add 有 347 次、每次 12 µs 纯发射地板）。
        #   现在 2 次发射搞定，且**确定性不变**：kernel A 每张量一个 block 写独立槽位
        #   （不用原子加），kernel B 用 sumsq_final 做固定顺序树归约。
        bufs = []
        for p in params:
            g = getattr(p, "grad", None)
            if g is None:
                continue
            gpu = getattr(g, "_gpu", None)
            if gpu is None:
                n = _clip_grad_norm_host(params, max_norm)
                return (n, 1.0) if defer_scale else n
            bufs.append(gpu)
        if bufs:
            # ★ 2026-11-20：改为**分片版多张量内核**（grid = Σ min(1024, ceil(m/256))）。
            #   历史：先是"逐张量 sumsq_parallel(2 次发射) + add_(1 次发射)" —— 321 个
            #   参数约 962 次发射，实测占步时 6%（fp32）/ 8.6%（amp=gemm）；
            #   后来改成"每张量 1 个 block"的多张量内核，但大张量只有 4.2 GB/s，
            #   只能加 `big <= 1<<20` 门槛退回老路（等于没修）。
            #   现在分片版对 98.3M 元素实测 900 GB/s，且**与老路逐位同值**，
            #   所以不再需要门槛：全部参数 2 次发射（+ 裁剪时 1 次缩放）。
            try:
                total = float(rt.sumsq_multi_total_sharded(bufs))
                use_dev = True
            except Exception:                    # noqa: BLE001 - 老后端没有分片内核
                if hasattr(rt, "sumsq_multi_total"):
                    try:
                        total = float(rt.sumsq_multi_total(bufs))
                        use_dev = True
                    except Exception:            # noqa: BLE001
                        use_dev = False
            if not use_dev:
                acc = None
                for gpu in bufs:
                    ss = rt.sumsq_parallel(gpu)
                    if acc is None:
                        acc = ss
                    else:
                        try:
                            rt.add_(acc, ss)
                        except Exception:        # noqa: BLE001
                            acc = rt.add(acc, ss)
                if acc is not None:
                    total = float(rt.read_scalar(acc))
                    use_dev = True
    if not use_dev:
        n = _clip_grad_norm_host(params, max_norm)
        return (n, 1.0) if defer_scale else n

    norm = float(np.sqrt(max(total, 0.0)))
    if defer_scale and max_norm is not None and max_norm > 0 and norm > max_norm:
        # ★ 只算 scale，不做物理缩放：缩放交给优化器内核（读梯度时一次乘）。
        return norm, float(max_norm / (norm + 1e-6))
    if max_norm is not None and max_norm > 0 and norm > max_norm:
        scale = max_norm / (norm + 1e-6)
        # ★ 同一次改动：裁剪时的 n 次 `scale_inplace` 合成一次 `scale_multi`
        #   （每 block 处理一个张量，无归约 ⇒ 天然确定性，结果与逐张量逐位一致）。
        gbufs = []
        cpu_ps = []
        for p in params:
            g = getattr(p, "grad", None)
            if g is None:
                continue
            gpu = getattr(g, "_gpu", None)
            if gpu is None:
                cpu_ps.append((p, g))
            else:
                gbufs.append(gpu)
        if gbufs:
            # ★ 2026-11-20：同样改成分片版（1 次发射，逐位等价 —— 乘法无归约）。
            #   旧的两个分支都要么 321 次 `scale_inplace`、要么"每张量 1 个 block"
            #   的 `scale_multi`（98.3M 元素实测 48 GB/s，反而更慢）。
            try:
                rt.scale_multi_sharded(gbufs, float(scale))
            except Exception:                    # noqa: BLE001 - 老后端
                for gpu in gbufs:
                    rt.scale_inplace(gpu, float(scale))
        for p, g in cpu_ps:
            p.grad = g * scale
    return (norm, 1.0) if defer_scale else norm


def _clip_grad_norm_host(params, max_norm):
    """CPU / numpy 梯度路径。"""
    total = 0.0
    for p in params:
        g = getattr(p, "grad", None)
        if g is None:
            continue
        arr = np.asarray(g.to_numpy() if hasattr(g, "to_numpy") else g, dtype=np.float64)
        total += float((arr * arr).sum())
    norm = float(np.sqrt(total))
    if max_norm is not None and max_norm > 0 and norm > max_norm:
        scale = max_norm / (norm + 1e-6)
        for p in params:
            g = getattr(p, "grad", None)
            if g is None:
                continue
            p.grad = g * scale
    return norm


# ===========================================================================
# 第二批核心算子（推理 + 训练都用得到）
#   归约：argmax / amax / amin / norm
#   损失：nll_loss / mse_loss
#   形状：chunk / tril / arange
#   采样：topk_indices（推理解码用）
#   优化：sgd_step
# 说明：这里用「numpy 前向 + 解析反向」实现（与 ops_plugin 同机制），
#       每个都在 tests/test_nn_ops.py 里与 PyTorch 对齐。
# ===========================================================================


def _numpy_op(name, fwd, bwd):
    """把 (numpy 前向, 解析反向) 包装成带 autograd 的算子（不注册到插件表）。"""

    def op(*args, **kw):
        tensors = [a for a in args if isinstance(a, Tensor)]
        arrs = [a.data if isinstance(a, Tensor) else a for a in args]
        out_data = np.asarray(fwd(*arrs, **kw), dtype=np.float32)
        need = any(getattr(a, "requires_grad", False) for a in args)
        out = Tensor(out_data, requires_grad=need, _parents=tuple(tensors))

        def bw(g, grads):
            gs = bwd(np.asarray(g, np.float32), out_data, arrs, **kw)
            if not isinstance(gs, (list, tuple)):
                gs = [gs]
            for a, gi in zip(args, gs):
                if isinstance(a, Tensor) and a.requires_grad and gi is not None:
                    _acc(grads, a, np.asarray(gi, dtype=np.float32))

        out._backward = bw
        return out

    op.__name__ = name
    op.__doc__ = "见 nn_ops.%s（与 torch 同名同义）" % (name,)
    return op


argmax = _numpy_op(
    "argmax",
    fwd=lambda x, dim=None: (np.argmax(x, axis=dim) if dim is not None else np.argmax(x)),
    bwd=lambda g, out, xs, dim=None: [np.zeros_like(xs[0], dtype=np.float32)],
)


def _ext_reduce(fn, tag):
    def fwd(x, dim=None, keepdim=False):
        if dim is None:
            return np.asarray(fn(x), dtype=np.float32)
        return np.asarray(fn(x, axis=dim, keepdims=keepdim), dtype=np.float32)

    def bwd(g, out, xs, dim=None, keepdim=False):
        # 与 torch 一致：最大值有并列时，梯度在并列位置**均分**（不是每个都给全额）
        x = xs[0].astype(np.float64)
        scale = float(np.asarray(g).reshape(-1)[0]) if np.ndim(g) == 0 else None
        if dim is None:
            target = np.asarray(fn(x))
            mask = (x == target).astype(np.float64)
            cnt = mask.sum()
            gg = scale if scale is not None else float(np.asarray(g).sum())
            return [((gg / cnt) * mask).astype(np.float32)]
        out_exp = np.expand_dims(out, dim) if not keepdim else out
        mask = (x == out_exp).astype(np.float64)
        cnt = mask.sum(axis=dim, keepdims=True)
        g_exp = (np.expand_dims(g, dim) if not keepdim else g).astype(np.float64)
        return [((g_exp / cnt) * mask).astype(np.float32)]

    return _numpy_op(tag, fwd=fwd, bwd=bwd)


amax = _ext_reduce(np.max, "amax")
amin = _ext_reduce(np.min, "amin")


def norm(x, p=2.0, dim=None, keepdim=False, eps=1e-12):
    """L2 范数（p=2）。梯度裁剪、评估指标都要用。"""
    if float(p) != 2.0:
        raise ValueError("norm: 目前只支持 p=2（收到 p=%r）。修法：用 p=2，或先 sqrt((x**2).sum())" % (p,))
    sq = x * x
    # 注意：Tensor.sum 的关键字是 keepdims（不是 keepdim）
    s = sq.sum(dim, keepdims=keepdim) if dim is not None else sq.sum()
    return (s + eps).sqrt()


def mse_loss(a, b, reduction="mean"):
    """均方误差；reduction 支持 'mean' / 'sum' / 'none'（none 时仍返回已折叠前的张量）。"""
    d = a - b
    sq = d * d
    if reduction == "mean":
        return sq.mean()
    if reduction == "sum":
        return sq.sum()
    if reduction == "none":
        return sq
    raise ValueError("mse_loss: 不支持的 reduction=%r。修法：用 'mean'/'sum'/'none'" % (reduction,))


def nll_loss(log_probs, target, reduction="mean"):
    """负对数似然：log_probs[M,V] 与 target[M]（整数）。

    与 `torch.nn.functional.nll_loss` 一致（target 越界会被明确报错，而不是静默出错）。
    """
    lp = np.asarray(log_probs.to_numpy(), dtype=np.float64)
    tg = np.asarray(target, dtype=np.int64).reshape(-1)
    if lp.ndim != 2:
        raise ValueError("nll_loss: log_probs 必须是 [N, V]，实际 %s。修法：先 log_softmax 再 reshape"
                         % (lp.shape,))
    if lp.shape[0] != tg.shape[0]:
        raise ValueError(
            "nll_loss: 样本数不一致 —— log_probs 有 %d 行，target 有 %d 个。修法：检查 batch 维度"
            % (lp.shape[0], tg.shape[0]))
    if tg.size and (tg.min() < 0 or tg.max() >= lp.shape[1]):
        raise ValueError(
            "nll_loss: target 越界 —— 取值 [%d, %d]，词表大小 %d。修法：检查标签是否含 ignore_index 之外的值"
            % (int(tg.min()), int(tg.max()), lp.shape[1]))
    n = lp.shape[0]
    picked = lp[np.arange(n), tg]
    if reduction == "mean":
        val = -picked.mean()
    elif reduction == "sum":
        val = -picked.sum()
    else:
        raise ValueError("nll_loss: 不支持的 reduction=%r。修法：用 'mean'/'sum'" % (reduction,))

    out = Tensor(np.asarray(val, np.float32), requires_grad=log_probs.requires_grad,
                 _parents=(log_probs,))

    def bw(g, grads):
        if not log_probs.requires_grad:
            return
        scale = float(np.asarray(g).reshape(-1)[0])
        dlp = np.zeros_like(lp)
        coef = -1.0 / n if reduction == "mean" else -1.0
        dlp[np.arange(n), tg] = coef
        _acc(grads, log_probs, (dlp * scale).astype(np.float32))

    out._backward = bw
    return out


def chunk(x, chunks, dim=0):
    """沿 dim 等分成 chunks 份（与 torch.chunk 一致：除不尽时最后一份更小）。"""
    if chunks <= 0:
        raise ValueError("chunk: chunks 必须 > 0，收到 %r" % (chunks,) + "。修法：传正整数（例如 chunks=4）")
    n = x.shape[dim]
    size = int(np.ceil(n / chunks))
    return split(x, size, dim)


def tril(x, diagonal=0):
    """下三角（其余置 0）。与 torch.tril 一致。"""
    n, m = x.shape[-1], x.shape[-2] if len(x.shape) > 1 else x.shape[-1]
    rows, cols = np.tril_indices(m, k=diagonal)
    mask = np.zeros((m, n), dtype=np.float32)
    mask[rows, cols] = 1.0
    return x * _tensor(mask)


def arange(start, end=None, step=1, dtype=np.float32):
    """与 torch.arange 一致的区间张量（只读，不参与求导）。"""
    if end is None:
        start, end = 0, start
    if step == 0:
        raise ValueError("arange: step 不能为 0" + "。修法：给一个非零 step（例如 1 或 -1）")
    return _tensor(np.arange(start, end, step, dtype=np.float32))


def topk_indices(x, k, dim=-1, largest=True):
    """返回 top-k 的**索引**（numpy int64）。推理解码（top-k 采样）要用。

    只返回索引、不带梯度 —— 采样是离散决策，本来就不该有梯度。
    """
    arr = np.asarray(x.to_numpy())
    kk = int(k)
    if not (1 <= kk <= arr.shape[dim]):
        raise ValueError(
            "topk_indices: k=%d 超出范围 [1, %d]。修法：k 不得超过该维长度"
            % (kk, arr.shape[dim]))
    if largest:
        idx = np.argpartition(-arr, kk - 1, axis=dim)[
            tuple(slice(None) if i != dim % arr.ndim else slice(0, kk)
                  for i in range(arr.ndim))]
    else:
        idx = np.argpartition(arr, kk - 1, axis=dim)[
            tuple(slice(None) if i != dim % arr.ndim else slice(0, kk)
                  for i in range(arr.ndim))]
    return np.asarray(idx, dtype=np.int64)


def sgd_step(params, lr, momentum=0.0, weight_decay=0.0, dampening=0.0, state=None):
    """SGD（可选 momentum / weight_decay），与 torch.optim.SGD 的更新式一致。

    state: dict，跨步保存动量缓冲（传同一个对象进来即可）。
    返回 state。
    """
    if state is None:
        state = {"momentum_buffers": {}}
    bufs = state.setdefault("momentum_buffers", {})
    for i, p in enumerate(params):
        g = getattr(p, "grad", None)
        if g is None:
            continue
        gd = np.asarray(g, dtype=np.float32)
        if weight_decay:
            gd = gd + np.float32(weight_decay) * np.asarray(p.data, np.float32)
        if momentum:
            buf = bufs.get(i)
            if buf is None:
                bufs[i] = gd.copy()
            else:
                bufs[i] = np.float32(momentum) * buf + np.float32(1.0 - dampening) * gd
            gd = bufs[i]
        p.data[...] = np.asarray(p.data, np.float32) - np.float32(lr) * gd
    return state


# ===========================================================================
# 第三批：剩余便宜算子（推理取样 + 训练常用）
# ===========================================================================

relu = _numpy_op(
    "relu",
    fwd=lambda x: np.maximum(x, 0.0),
    bwd=lambda g, out, xs: [g * (xs[0] > 0).astype(np.float32)],
)


def cumsum(x, dim=0):
    """沿 dim 前缀和（torch.cumsum）。top-p 采样要用。"""
    arr = np.asarray(x.data, dtype=np.float32)
    if not (-arr.ndim <= dim < arr.ndim):
        raise ValueError("cumsum: dim=%r 越界（张量有 %d 维）。修法：dim 取 [-%d, %d]"
                         % (dim, arr.ndim, arr.ndim, arr.ndim - 1))
    out_data = np.cumsum(arr, axis=dim, dtype=np.float32)
    out = Tensor(out_data, requires_grad=x.requires_grad, _parents=(x,))

    def bw(g, grads):
        if not x.requires_grad:
            return
        gg = np.asarray(g, np.float32)
        # cumsum 的反向是「反向累加」
        rev = np.flip(np.cumsum(np.flip(gg, axis=dim), axis=dim, dtype=np.float32), axis=dim)
        _acc(grads, x, np.ascontiguousarray(rev))

    out._backward = bw
    return out


def addmm(bias, a, b, beta=1.0, alpha=1.0):
    """beta*bias + alpha*(a @ b)（torch.addmm）。bias 融合进 GEMM 是训练热点。"""
    if a.shape[-1] != b.shape[0]:
        raise ValueError(
            "addmm: 形状不匹配 —— a%s @ b%s（a 的最后一维 %d ≠ b 的第一维 %d）。修法：检查转置/reshape"
            % (a.shape, b.shape, a.shape[-1], b.shape[0]))
    return bias * float(beta) + (a @ b) * float(alpha)


_RNG = {"gen": np.random.default_rng(0), "seed": 0}


def manual_seed(seed):
    """设置随机种子（影响 randn）。与 torch.manual_seed 一样是全局状态。"""
    _RNG["seed"] = int(seed)
    _RNG["gen"] = np.random.default_rng(int(seed))
    return int(seed)


def randn(*shape, dtype=np.float32):
    """标准正态随机张量（不参与求导）。shape 支持传元组或展开参数。"""
    if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
        shape = tuple(shape[0])
    return _tensor(np.asarray(_RNG["gen"].standard_normal(shape), dtype=np.float32))


def multinomial(logits, num_samples=1):
    """按 softmax(logits) 采样（推理解码用）。只返回索引，无梯度。"""
    arr = np.asarray(logits.to_numpy(), dtype=np.float64).reshape(-1)
    p = np.exp(arr - arr.max())
    p = p / p.sum()
    idx = _RNG["gen"].choice(arr.size, size=int(num_samples), p=p)
    return np.asarray(idx, dtype=np.int64)


def log_softmax(x, dim=-1):
    """数值稳定的 log_softmax（numpy + 解析反向）。"""
    arr = np.asarray(x.data, dtype=np.float64)
    m = arr.max(axis=dim, keepdims=True)
    z = arr - m
    lse = np.log(np.exp(z).sum(axis=dim, keepdims=True))
    out_data = (z - lse).astype(np.float32)
    out = Tensor(out_data, requires_grad=x.requires_grad, _parents=(x,))

    def bw(g, grads):
        if not x.requires_grad:
            return
        gg = np.asarray(g, np.float32)
        p_ = np.exp(out_data)
        _acc(grads, x, (gg - p_ * gg.sum(axis=dim, keepdims=True)).astype(np.float32))

    out._backward = bw
    return out


def cross_entropy(logits, target, reduction="mean"):
    """交叉熵：logits[N,V] + target[N]，numpy 前向 + 解析反向（不依赖后端核）。

    与 `torch.nn.functional.cross_entropy` 一致（默认 mean）。
    """
    # target 允许传 Tensor（很多人会直接传），不处理的话会报
    # "TypeError: int() argument must be ... not 'Tensor'"，完全看不出哪错了
    if hasattr(target, "to_numpy") or hasattr(target, "data"):
        try:
            target = target.to_numpy() if hasattr(target, "to_numpy") else target.data
        except Exception:                          # noqa: BLE001  设备上的张量
            raise TypeError(
                "cross_entropy: target 必须在 CPU 上（或先 .to_numpy()）。"
                "修法：把标签留在 numpy，只把 logits 放设备")
    lg = np.asarray(logits.data, dtype=np.float64)
    tg = np.asarray(target, dtype=np.int64).reshape(-1)
    if lg.ndim != 2:
        raise ValueError("cross_entropy: logits 必须是 [N, V]，实际 %s。修法：先 reshape 成二维"
                         % (lg.shape,))
    if lg.shape[0] != tg.shape[0]:
        raise ValueError(
            "cross_entropy: 样本数不一致 —— logits 有 %d 行，target 有 %d 个。修法：检查 batch 维"
            % (lg.shape[0], tg.shape[0]))
    if tg.size and (tg.min() < 0 or tg.max() >= lg.shape[1]):
        raise ValueError(
            "cross_entropy: target 越界 —— 取值 [%d, %d]，词表大小 %d。修法：检查标签范围"
            % (int(tg.min()), int(tg.max()), lg.shape[1]))

    n, v = lg.shape
    if n == 0:
        # 空 batch（或整批都被 loss mask 掉）是**真实场景**：
        # 之前这里直接算 picked.mean()，对空数组返回 NaN，然后 NaN 会顺着
        # 梯度污染整个模型 —— 而日志上只看到 "loss=nan"。
        out0 = Tensor(np.asarray(0.0, np.float32),
                      requires_grad=logits.requires_grad, _parents=(logits,))

        def bw0(g, grads):
            if not logits.requires_grad:
                return
            _acc(grads, logits, np.zeros(tuple(logits.shape), np.float32))

        out0._backward = bw0
        return out0
    m = lg.max(axis=1, keepdims=True)
    z = lg - m
    lse = np.log(np.exp(z).sum(axis=1, keepdims=True))
    logp = z - lse
    picked = logp[np.arange(n), tg]
    if reduction == "mean":
        val = -picked.mean()
    elif reduction == "sum":
        val = -picked.sum()
    else:
        raise ValueError("cross_entropy: 不支持的 reduction=%r。修法：用 'mean'/'sum'" % (reduction,))

    out = Tensor(np.asarray(val, np.float32), requires_grad=logits.requires_grad,
                 _parents=(logits,))

    def bw(g, grads):
        if not logits.requires_grad:
            return
        scale = float(np.asarray(g).reshape(-1)[0])
        coef = scale / n if reduction == "mean" else scale
        dl = np.exp(logp)
        dl[np.arange(n), tg] -= 1.0
        _acc(grads, logits, (dl * coef).astype(np.float32))

    out._backward = bw
    return out



# ===========================================================================
# einsum（R104 通用版）：省略号 / 重复下标（对角）/ 任意操作数 / size-1 广播 / autograd
#
# 前向：把 '...' 展开成具体字母 → 重复下标按对角压缩（np.einsum('ii->i', x)）
#       → 对每个标号做显式 np.broadcast_to（numpy einsum 不会自动广播显式 label）
#       → np.einsum 一次算完。
# 反向（VJP）：对第 i 个操作数（压缩后全是 uniquel 字母的 term t_i）：
#       dL/dD_i = einsum(rhs(g) + 其它操作数 -> t_i)
#   缺 label（只在该操作数出现、被求和掉的）补一个全 1 张量；广播过的 size-1 维先
#   sum 回 size 1；被对角压缩过的再 scatter 回原形状。与 torch.einsum 同一数学。
# ===========================================================================

_EINSUM_ALPHA = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"


def _einsum_lhs_terms(subscripts, ops):
    """Split subscripts, expand ellipsis to letters, validate shapes.

    Returns (exp_terms, rhs, ell) where exp_terms[i] is operand i's expanded
    term (duplicates kept), rhs is the explicit output term.
    """
    eq = subscripts.replace(" ", "")
    if "->" in eq:
        lhs, rhs_in = eq.split("->")
    else:
        lhs, rhs_in = eq, None
    terms = lhs.split(",") if lhs else []
    if len(terms) != len(ops):
        raise ValueError("einsum 操作数个数 %d 和方程 %r 不一致" % (len(ops), subscripts)
                         + "。修法：让逗号分隔的下标组数与操作数个数一致")
    used = set(c for c in eq if c.isalpha())
    avail = [c for c in _EINSUM_ALPHA if c not in used]

    ell_rank = []
    for t, o in zip(terms, ops):
        n_alpha = sum(1 for c in t if c.isalpha())
        if t.count("...") > 1:
            raise ValueError("einsum 每个下标组最多一个省略号：%r" % subscripts
                             + "。修法：只写一个 '...'")
        if "..." in t:
            r = int(o.ndim) - n_alpha
            if r < 0:
                raise ValueError("einsum: 下标 %r 的字母数 %d 超过张量维度 %d"
                                 % (t, n_alpha, o.ndim)
                                 + "。修法：检查下标与输入形状")
        else:
            if n_alpha != int(o.ndim):
                raise ValueError("einsum: 下标 %r 字母数 %d != 张量维度 %d"
                                 % (t, n_alpha, o.ndim)
                                 + "。修法：检查下标与输入形状（缺的维用 '...'）")
            r = 0
        ell_rank.append(r)
    n_ell = max(ell_rank) if ell_rank else 0
    if n_ell > len(avail):
        raise ValueError("einsum 省略号维太多（%d）字母不够用" % n_ell
                         + "。修法：先 reshape 合并 batch 维")
    ell = avail[:n_ell]

    exp_terms = []
    for t, r in zip(terms, ell_rank):
        if "..." in t:
            t2 = t.replace("...", "".join(ell[n_ell - r:]) if r else "")
        else:
            t2 = t
        exp_terms.append(t2)

    if rhs_in is None:
        cnt = {}
        for t in exp_terms:
            for c in t:
                cnt[c] = cnt.get(c, 0) + 1
        once = sorted(c for c, k in cnt.items() if k == 1 and c not in ell)
        rhs = "".join(ell) + "".join(once)
    else:
        rhs = rhs_in.replace("...", "".join(ell))
        if len(rhs) != len(set(rhs)):
            raise ValueError("einsum: 输出下标不能重复：%r" % subscripts
                             + "。修法：输出下标每个字母只能出现一次")
        allin = set("".join(exp_terms))
        for c in rhs:
            if c not in allin:
                raise ValueError("einsum: 输出下标 %r 不在输入里：%r" % (c, subscripts)
                                 + "。修法：检查 -> 右侧的字母")
    for t2, o in zip(exp_terms, ops):
        if len(t2) != int(o.ndim):
            raise ValueError("einsum: 下标 %r 展开后长度 %d != 张量维度 %d"
                             % (t2, len(t2), o.ndim)
                             + "。修法：检查省略号/下标与形状")
    return exp_terms, rhs, ell


def _einsum_host_array(o):
    """einsum 内部：Tensor → numpy float32（CUDA → to_numpy）。"""
    if isinstance(o, Tensor):
        if getattr(o, "device", "cpu") == "cuda":
            return np.asarray(o.to_numpy(), np.float32)
        return np.asarray(o.data, np.float32)
    return np.asarray(o, np.float32)


def _einsum_normalize(exp_terms, rhs, ops):
    """Compress diagonals + explicit broadcast -> unique-letter terms & arrays."""
    sizes = {}
    for t2, o in zip(exp_terms, ops):
        shape = tuple(int(s) for s in o.shape)
        for c, n in zip(t2, shape):
            prev = sizes.get(c)
            if prev is None:
                sizes[c] = n
            elif prev != n and prev != 1 and n != 1:
                raise ValueError("einsum: 标号 %r 的维度大小不一致（%d vs %d）"
                                 % (c, prev, n)
                                 + "。修法：对应维须相等或其中一个为 1")
            elif prev == 1 and n != 1:
                sizes[c] = n
    norm_arrays, norm_terms, infos = [], [], []
    for t2, o in zip(exp_terms, ops):
        arr = _einsum_host_array(o)
        uniq = "".join(dict.fromkeys(t2))          # 保序去重
        compressed = len(uniq) < len(t2)
        if compressed:
            arr_c = np.einsum(t2 + "->" + uniq, arr).astype(np.float32)
        else:
            arr_c = arr
        pre_shape = tuple(int(s) for s in arr_c.shape)
        tgt = tuple(sizes[c] for c in uniq)
        if pre_shape != tgt:
            if len(pre_shape) != len(tgt) or any(
                    a != 1 and a != t for a, t in zip(pre_shape, tgt)):
                raise ValueError("einsum: 无法广播 %s -> %s" % (pre_shape, tgt)
                                 + "。修法：对应维须相等或为 1")
            arr_c = np.broadcast_to(arr_c, tgt).astype(np.float32)
        norm_arrays.append(arr_c)
        norm_terms.append(uniq)
        infos.append({"term": t2, "uniq": uniq, "orig_shape": tuple(int(s) for s in arr.shape),
                      "pre_shape": pre_shape, "compressed": compressed})
    return norm_arrays, norm_terms, infos, sizes


def _einsum_vjp_general(norm_arrays, norm_terms, rhs, infos, sizes, grad, i):
    """VJP wrt normalized operand i (then un-broadcast / diagonal-scatter)."""
    uniq = norm_terms[i]
    others_t = [norm_terms[j] for j in range(len(norm_arrays)) if j != i]
    others_a = [norm_arrays[j] for j in range(len(norm_arrays)) if j != i]
    provided = set(rhs)
    for t in others_t:
        provided.update(t)
    missing = [c for c in uniq if c not in provided]
    g = np.asarray(grad, np.float32)
    args, arg_terms = [], []
    g_scalar = None
    if rhs != "":
        args.append(g); arg_terms.append(rhs)
    else:
        g_scalar = np.float32(g.reshape(()))     # 输出是 0-d：g 是标量，最后乘回来
    args.extend(others_a); arg_terms.extend(others_t)
    if missing:
        mt = "".join(missing)
        args.append(np.ones(tuple(sizes[c] for c in missing), np.float32))
        arg_terms.append(mt)
    if not args:
        res = np.ones(tuple(sizes[c] for c in uniq), np.float32)
    else:
        res = np.einsum(",".join(arg_terms) + "->" + uniq, *args).astype(np.float32)
    if g_scalar is not None:
        res = res * g_scalar
    res = np.asarray(res, np.float32)
    pre = infos[i]["pre_shape"]
    for a in range(res.ndim):
        if pre[a] == 1 and res.shape[a] != 1:
            res = res.sum(axis=a, keepdims=True)
    res = res.reshape(pre)
    if infos[i]["compressed"]:
        t2 = infos[i]["term"]
        orig = infos[i]["orig_shape"]
        z = np.zeros(orig, np.float32)
        coords = []
        for c in t2:
            k = uniq.index(c)
            sh = [1] * len(uniq)
            sh[k] = res.shape[k]
            coord = np.arange(res.shape[k], dtype=np.int64).reshape(sh)
            coords.append(np.broadcast_to(coord, res.shape))
        z[tuple(coords)] = res
        res = z
    return res.astype(np.float32)


def einsum(subscripts, *operands):
    """通用 einsum（与 torch.einsum 同语义）：省略号 / 重复下标 / 任意操作数 / size-1 广播。

    支持 `"ij,jk->ik"`、`"bhid,bhjd->bhij"`、`"...ij,...jk->...ik"`、`"ij,jk,kl->il"`、
    `"ii->i"`、`"ii->"`、隐式输出（`"ij,jk"`）、0-d 标量操作数。CPU host（numpy），
    autograd 走通用 VJP。**R151: CUDA 输入走 host-fallback**（numpy 算值 → CUDA Tensor；
    反向 GpuBuf 梯度 to_numpy → 同一 VJP → h2d 回 `_acc`）。
    """
    ops = [o if isinstance(o, Tensor) else _tensor(o) for o in operands]
    if not ops:
        raise ValueError("einsum 至少需要 1 个操作数" + "。修法：传入至少一个张量")
    is_cuda = any(getattr(o, "device", "cpu") == "cuda" for o in ops)
    if not is_cuda and not all(np.issubdtype(np.asarray(o.data).dtype, np.floating) for o in ops):
        raise NotImplementedError("einsum 目前只支持浮点张量"
                                  + "。修法：先转成 float32 张量")
    exp_terms, rhs, _ell = _einsum_lhs_terms(subscripts, ops)
    norm_arrays, norm_terms, infos, sizes = _einsum_normalize(exp_terms, rhs, ops)
    out_data = np.asarray(
        np.einsum(",".join(norm_terms) + "->" + rhs, *norm_arrays), np.float32)
    if out_data.ndim > 0:                 # 保留 0-d（torch einsum('i,i->') 给 0-d）
        out_data = np.ascontiguousarray(out_data)
    need = any(o.requires_grad for o in ops)

    if not is_cuda:
        out = Tensor(out_data, requires_grad=need, _parents=tuple(ops))

        def bw(g, grads):
            for i, o in enumerate(ops):
                if o.requires_grad:
                    gi = _einsum_vjp_general(norm_arrays, norm_terms, rhs, infos, sizes, g, i)
                    _acc(grads, o, gi)

        out._backward = bw
        return out

    # R151: CUDA host-fallback（值 numpy；反向 GpuBuf → numpy → VJP → h2d）
    from . import _cuda as _cuda_fn
    rt = _cuda_fn()
    out = Tensor._from_gpu(rt.h2d(np.asarray(out_data, np.float32)), requires_grad=need,
                           _parents=tuple(ops))
    if need:
        def bw(g, grads):
            gg = np.asarray(g.to_numpy(), np.float32)
            for i, o in enumerate(ops):
                if o.requires_grad:
                    gi = _einsum_vjp_general(norm_arrays, norm_terms, rhs, infos, sizes, gg, i)
                    _acc(grads, o, rt.h2d(np.ascontiguousarray(gi.astype(np.float32))))

        out._backward = bw
    return out
