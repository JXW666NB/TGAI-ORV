# -*- coding: utf-8 -*-
"""R228 — 音频/信号频域前端（FFT / 窗函数 / STFT / iSTFT / Mel）。

TGAI V3 原生多模态（音频 / 图片 / 视频）的音频地基。ORV 张量只有实数 float32
（没有 complex dtype），因此频域接口用**实数打包**表示复数：

    [..., freq, time, 2]   最后一维 = [real, imag]

这与 PyTorch `torch.stft`（complex `[..., freq, time]`）一一对应：
`T.stft(x)[..., 0]` ↔ `torch.stft(x).real`，`T.stft(x)[..., 1]` ↔ `.imag`。
（若以后 ORV 支持 complex dtype，可以再加 `return_complex=True` 的原生路径。）

提供：
  * 窗函数：`hann_window / hamming_window / blackman_window / bartlett_window /
    kaiser_window`（torch 公式，periodic 默认 True）。
  * FFT（实数打包）：
      `fft(x, n=None, dim=-1, norm="backward")`   → [..., n, 2]
      `ifft(spec, n=None, dim=-1, norm="backward")` → [..., n]（实部；虚部丢弃）
      `rfft(x, n=None, dim=-1, norm="backward")`  → [..., n//2+1, 2]
      `irfft(spec, n=None, dim=-1, norm="backward")` → [..., n]
  * STFT：`stft`（packed）、`stft_mag`（幅值 `|X|`）、`stft_power`（`|X|^2`）、
    `istft`（packed 或 `(real, imag)` 传入，重叠相加重建波形）。
      语义对齐 `torch.stft / torch.istft`：center / pad_mode / normalized /
      onesided / win_length（窗在 n_fft 内居中零填充）/ length。
  * Mel：`hz_to_mel` / `mel_to_hz` / `melscale_fbanks` / `mel_spectrogram`
    （对齐 torchaudio：HTK/Slaney 两种 mel scale、norm="slaney"、power、
    n_fft/win_length/hop_length/center/pad_mode/onesided/normalized）。

实现：组合式（DFT 基矩阵 matmul + unfold 分帧 + 分块重叠相加），
前向/反向都走 ORV autograd（CPU 与 CUDA 共用）；不写新内核。
性能：组合式 DFT 是 O(n_fft^2)，比 cuFFT 慢（正确性优先；原生 cuFFT 内核留待后续，
见 docs/EXTERNAL_SVS_2026-11-15.md 的结论）。
"""
import math

import numpy as np

from . import Tensor, _as_tensor

__all__ = [
    "hann_window", "hamming_window", "blackman_window", "bartlett_window",
    "kaiser_window", "fft", "ifft", "rfft", "irfft", "stft", "stft_mag",
    "stft_power", "istft", "hz_to_mel", "mel_to_hz", "melscale_fbanks",
    "mel_spectrogram", "amplitude_to_db", "power_to_db", "db_to_amplitude",
    "db_to_power",
]

_BASIS_CACHE = {}


def _const(arr, device):
    """numpy 常量 → Tensor，放到指定设备（CPU/CUDA）。"""
    t = Tensor(np.ascontiguousarray(np.asarray(arr, np.float32)))
    dev = str(device)
    if getattr(t, "device", "cpu") != dev:
        t = t.to(dev)
    return t


def _prod(seq):
    n = 1
    for v in seq:
        n *= int(v)
    return n


def _norm_dim(dim, ndim, name="dim"):
    d = int(dim)
    if d < 0:
        d += int(ndim)
    if d < 0 or d >= int(ndim):
        raise IndexError("%s=%d 越界（ndim=%d）。修法：dim 取 [-ndim, ndim)" % (name, int(dim), int(ndim)))
    return d


def _move_to_last(x, d):
    """把轴 d 移到最后一维；返回 (x_moved, order)。order[new_axis] = old_axis。"""
    nd = len(tuple(x.shape))
    order = [i for i in range(nd) if i != d] + [d]
    if order == list(range(nd)):
        return x, order
    return x.permute(*order), order


def _restore_axes(y, nd, target, order, pair=False):
    """_move_to_last 的逆（target 维现在是 y 的 nd-1 轴；pair=True 时末尾多一维 2）。"""
    perm = []
    for i in range(nd):
        perm.append(nd - 1 if i == target else order.index(i))
    if pair:
        perm.append(nd)
    if perm == list(range(len(perm))):
        return y
    return y.permute(*perm)


def _pad_truncate_last(x, n, name):
    """沿最后一维零填充（不足 n）或截断（超过 n）；n=None 保持原长。返回 (x, N)。"""
    L = int(x.shape[-1])
    if n is None:
        return x, L
    N = int(n)
    if N <= 0:
        raise ValueError("%s: n 必须 > 0，收到 %r" % (name, n))
    if L < N:
        from . import pad as _pad
        return _pad(x, (0, N - L), mode="constant", value=0.0), N
    if L > N:
        from . import narrow as _narrow
        return _narrow(x, len(tuple(x.shape)) - 1, 0, N), N
    return x, N


def _check_norm(norm):
    if norm not in ("backward", "ortho", "forward"):
        raise ValueError("norm 只支持 'backward' | 'ortho' | 'forward'，收到 %r" % (norm,))


def _forward_scale(norm, N):
    if norm == "ortho":
        return 1.0 / math.sqrt(float(N))
    if norm == "forward":
        return 1.0 / float(N)
    return 1.0


def _inverse_base_scale(norm, N):
    if norm == "ortho":
        return 1.0 / math.sqrt(float(N))
    if norm == "forward":
        return 1.0
    return 1.0 / float(N)


def _get_forward_basis(n, f_count, device):
    """[n, f_count] 的 cos/sin 矩阵：re = x @ cos_mat，im = x @ sin_mat（X_k = Σ x_t e^{-2πi kt/n}）。"""
    key = ("fwd", int(n), int(f_count), str(device))
    hit = _BASIS_CACHE.get(key)
    if hit is not None:
        return hit
    n = int(n)
    f_count = int(f_count)
    t = np.arange(n, dtype=np.float64)[:, None]
    k = np.arange(f_count, dtype=np.float64)[None, :]
    ang = (2.0 * np.pi / float(n)) * t * k
    cos_m = _const(np.cos(ang), device)
    sin_m = _const(-np.sin(ang), device)
    _BASIS_CACHE[key] = (cos_m, sin_m)
    return cos_m, sin_m


def _get_inverse_basis(n, f_count, onesided, base_scale, device):
    """[f_count, n] 的逆 DFT 基（已含 base_scale 与 Hermitian 对称的 2×）。

    x_t = Σ_k (Re_k cos(2πkt/n) - Im_k sin(2πkt/n)) * scale_k。
    onesided 时：k=0 与（偶数 n 的）Nyquist 系数 1×，其余 2×；full 时全部 1×。
    """
    key = ("inv", int(n), int(f_count), bool(onesided), float(base_scale), str(device))
    hit = _BASIS_CACHE.get(key)
    if hit is not None:
        return hit
    n = int(n)
    f_count = int(f_count)
    k = np.arange(f_count, dtype=np.float64)[:, None]
    t = np.arange(n, dtype=np.float64)[None, :]
    ang = (2.0 * np.pi / float(n)) * k * t
    scale = np.full((f_count, 1), float(base_scale), dtype=np.float64)
    if onesided:
        if f_count > 1:
            scale[1:, 0] = 2.0 * float(base_scale)
        scale[0, 0] = float(base_scale)
        if n % 2 == 0 and f_count > 1:
            scale[f_count - 1, 0] = float(base_scale)
    cos_inv = _const(np.cos(ang) * scale, device)
    sin_inv = _const(np.sin(ang) * scale, device)
    _BASIS_CACHE[key] = (cos_inv, sin_inv)
    return cos_inv, sin_inv


def _pack_pair(re, im):
    """[M,F] + [M,F] → [M,F,2]（最后一维 real/imag）。"""
    from . import cat as _cat
    re3 = re.reshape(*tuple(int(s) for s in re.shape), 1)
    im3 = im.reshape(*tuple(int(s) for s in im.shape), 1)
    return _cat([re3, im3], dim=len(tuple(re3.shape)) - 1)


def _unpack_pair(spec, name):
    """[..., F, 2] → (re, im)，各为 [...]。"""
    spec = _as_tensor(spec)
    nd = len(tuple(spec.shape))
    if nd < 2 or int(spec.shape[-1]) != 2:
        raise ValueError("%s: 需要最后一维为 2 的实数打包复数张量 [..., F, 2]，收到 shape=%s"
                         % (name, tuple(spec.shape)))
    from . import narrow as _narrow
    re = _narrow(spec, nd - 1, 0, 1).reshape(*tuple(int(s) for s in spec.shape[:-1]))
    im = _narrow(spec, nd - 1, 1, 1).reshape(*tuple(int(s) for s in spec.shape[:-1]))
    return re, im


# ─────────────────────────── 窗函数 ───────────────────────────


def _window_common(window_length, periodic, device, dtype, name):
    n = int(window_length)
    if n < 0:
        raise ValueError("%s: window_length 必须 >= 0，收到 %r" % (name, window_length))
    if dtype is not None and str(dtype) not in ("float32", "torch.float32", "float"):
        # ORV 张量统一 float32；只接受 float32/None
        if "float32" not in str(dtype):
            raise NotImplementedError("%s: ORV 张量只支持 float32，收到 dtype=%r" % (name, dtype))
    dev = "cpu" if device is None else str(device)
    if n == 0:
        return _const(np.zeros(0, np.float32), dev)
    if n == 1:
        return _const(np.ones(1, np.float32), dev)
    denom = float(n if periodic else n - 1)
    return dev, np.arange(n, dtype=np.float64) * (2.0 * np.pi / denom)


def hann_window(window_length, periodic=True, device="cpu", dtype=None):
    """torch.hann_window：0.5 - 0.5 cos(2πk/N)；periodic=True 分母 n，False 分母 n-1。"""
    r = _window_common(window_length, periodic, device, dtype, "hann_window")
    if isinstance(r, Tensor):
        return r
    dev, x = r
    return _const(0.5 - 0.5 * np.cos(x), dev)


def hamming_window(window_length, periodic=True, alpha=0.54, beta=0.46, device="cpu", dtype=None):
    """torch.hamming_window：alpha - beta cos(2πk/N)（默认 0.54/0.46）。"""
    r = _window_common(window_length, periodic, device, dtype, "hamming_window")
    if isinstance(r, Tensor):
        return r
    dev, x = r
    return _const(float(alpha) - float(beta) * np.cos(x), dev)


def blackman_window(window_length, periodic=True, device="cpu", dtype=None):
    """torch.blackman_window：0.42 - 0.5 cos(x) + 0.08 cos(2x)。"""
    r = _window_common(window_length, periodic, device, dtype, "blackman_window")
    if isinstance(r, Tensor):
        return r
    dev, x = r
    return _const(0.42 - 0.5 * np.cos(x) + 0.08 * np.cos(2.0 * x), dev)


def bartlett_window(window_length, periodic=True, device="cpu", dtype=None):
    """torch.bartlett_window：1 - |2k/N - 1|。"""
    r = _window_common(window_length, periodic, device, dtype, "bartlett_window")
    if isinstance(r, Tensor):
        return r
    dev, x = r
    n = int(window_length)
    denom = float(n if periodic else n - 1)
    k = np.arange(n, dtype=np.float64)
    return _const(1.0 - np.abs(2.0 * k / denom - 1.0), dev)


def kaiser_window(window_length, periodic=True, beta=12.0, device="cpu", dtype=None):
    """torch.kaiser_window：I0(beta sqrt(1 - (2k/N - 1)^2)) / I0(beta)。"""
    r = _window_common(window_length, periodic, device, dtype, "kaiser_window")
    if isinstance(r, Tensor):
        return r
    dev, _ = r
    n = int(window_length)
    denom = float(n if periodic else n - 1)
    k = np.arange(n, dtype=np.float64)
    u = 2.0 * k / denom - 1.0
    arg = np.clip(1.0 - u * u, 0.0, None)
    b = float(beta)
    w = np.i0(b * np.sqrt(arg)) / np.i0(b)
    return _const(w, dev)


# ─────────────────────────── FFT（实数打包） ───────────────────────────


def rfft(input, n=None, dim=-1, norm="backward"):
    """实数输入 → 单边频谱，**实数打包** [..., n//2+1, 2]（最后一维 real/imag）。

    对应 `torch.fft.rfft(x, n, dim, norm)` 的复数值：`[..., 0]` = `.real`，`[..., 1]` = `.imag`。
    """
    _check_norm(norm)
    x = _as_tensor(input)
    nd = len(tuple(x.shape))
    if nd < 1:
        raise ValueError("rfft 需要至少 1 维输入")
    target = _norm_dim(dim, nd, "dim")
    xp, order = _move_to_last(x, target)
    xp, N = _pad_truncate_last(xp, n, "rfft")
    F = N // 2 + 1
    lead = tuple(int(s) for s in xp.shape[:-1])
    M = _prod(lead)
    sf = _forward_scale(norm, N)
    if getattr(xp, "device", "cpu") == "cuda" and M > 0:
        # R239: 原生 radix-2 FFT（N 为 2 的幂且 ≤4096）；否则回退 DFT 基 matmul
        from .native_kernels import fft_real as _native_fft_real
        _res = _native_fft_real(xp.reshape(M, N), True, sf)
        if _res is not None:
            return _restore_axes(_res.reshape(*(lead + (F, 2))), nd, target, order, pair=True)
    X2 = xp.reshape(M, N)
    cos_m, sin_m = _get_forward_basis(N, F, xp.device)
    re = X2 @ cos_m
    im = X2 @ sin_m
    if sf != 1.0:
        re = re * sf
        im = im * sf
    out = _pack_pair(re, im).reshape(*(lead + (F, 2)))
    return _restore_axes(out, nd, target, order, pair=True)


def irfft(input, n=None, dim=-1, norm="backward"):
    """单边打包频谱 [..., F, 2] → 实数信号 [..., n]（对应 torch.fft.irfft）。

    n=None 时按偶数长度 2*(F-1) 推断（与 torch 一致：无法从 F 推出奇数原长）。
    """
    _check_norm(norm)
    spec = _as_tensor(input)
    if len(tuple(spec.shape)) < 2 or int(spec.shape[-1]) != 2:
        raise ValueError("irfft 需要 [..., F, 2] 打包频谱，收到 shape=%s" % (tuple(spec.shape),))
    S = tuple(int(s) for s in spec.shape[:-1])
    nd = len(S)
    target = _norm_dim(dim, nd, "dim")
    re, im = _unpack_pair(spec, "irfft")
    re_p = re.permute(*[i for i in range(nd) if i != target] + [target])
    im_p = im.permute(*[i for i in range(nd) if i != target] + [target])
    order = [i for i in range(nd) if i != target] + [target]
    lead = tuple(int(s) for s in re_p.shape[:-1])
    M = _prod(lead)
    F = S[target]
    if n is None:
        N = 2 * (F - 1)
        if N <= 0:
            raise ValueError("irfft: 无法从 F=%d 推断 n；请显式传 n" % F)
    else:
        N = int(n)
        if N <= 0:
            raise ValueError("irfft: n 必须 > 0，收到 %r" % (n,))
        if F != N // 2 + 1:
            raise ValueError("irfft: F=%d 与 n=%d 不匹配（应为 n//2+1=%d）" % (F, N, N // 2 + 1))
    base = _inverse_base_scale(norm, N)
    if getattr(spec, "device", "cpu") == "cuda" and M > 0:
        # R239: 原生 radix-2 逆 FFT（Hermitian 扩展 + IFFT）；否则回退逆 DFT 基 matmul
        from .native_kernels import ifft_packed as _native_ifft_packed
        _nd = len(tuple(spec.shape)) - 1
        _perm = [i for i in range(nd) if i != target] + [target, _nd]
        _sp = spec.permute(*_perm).reshape(M, F, 2)
        _res = _native_ifft_packed(_sp, N, True, base)
        if _res is not None:
            return _restore_axes(_res.reshape(*(lead + (N,))), nd, target, order, pair=False)
    cos_i, sin_i = _get_inverse_basis(N, F, True, base, spec.device)
    re2 = re_p.reshape(M, F)
    im2 = im_p.reshape(M, F)
    y = re2 @ cos_i - im2 @ sin_i
    y = y.reshape(*(lead + (N,)))
    return _restore_axes(y, nd, target, order, pair=False)


def fft(input, n=None, dim=-1, norm="backward"):
    """双侧 FFT（实数打包）：[..., n, 2]（对应 torch.fft.fft 的 real/imag）。"""
    _check_norm(norm)
    x = _as_tensor(input)
    nd = len(tuple(x.shape))
    if nd < 1:
        raise ValueError("fft 需要至少 1 维输入")
    target = _norm_dim(dim, nd, "dim")
    xp, order = _move_to_last(x, target)
    xp, N = _pad_truncate_last(xp, n, "fft")
    lead = tuple(int(s) for s in xp.shape[:-1])
    M = _prod(lead)
    sf = _forward_scale(norm, N)
    if getattr(xp, "device", "cpu") == "cuda" and M > 0:
        # R239: 原生 radix-2 FFT（双侧）；否则回退 DFT 基 matmul
        from .native_kernels import fft_real as _native_fft_real
        _res = _native_fft_real(xp.reshape(M, N), False, sf)
        if _res is not None:
            return _restore_axes(_res.reshape(*(lead + (N, 2))), nd, target, order, pair=True)
    X2 = xp.reshape(M, N)
    cos_m, sin_m = _get_forward_basis(N, N, xp.device)
    re = X2 @ cos_m
    im = X2 @ sin_m
    if sf != 1.0:
        re = re * sf
        im = im * sf
    out = _pack_pair(re, im).reshape(*(lead + (N, 2)))
    return _restore_axes(out, nd, target, order, pair=True)


def ifft(input, n=None, dim=-1, norm="backward"):
    """双侧打包频谱 [..., n, 2] → 实数序列 [..., n]（对应 torch.fft.ifft 的实部）。"""
    _check_norm(norm)
    spec = _as_tensor(input)
    if len(tuple(spec.shape)) < 2 or int(spec.shape[-1]) != 2:
        raise ValueError("ifft 需要 [..., n, 2] 打包频谱，收到 shape=%s" % (tuple(spec.shape),))
    S = tuple(int(s) for s in spec.shape[:-1])
    nd = len(S)
    target = _norm_dim(dim, nd, "dim")
    re, im = _unpack_pair(spec, "ifft")
    order = [i for i in range(nd) if i != target] + [target]
    re_p = re.permute(*order)
    im_p = im.permute(*order)
    lead = tuple(int(s) for s in re_p.shape[:-1])
    M = _prod(lead)
    F = S[target]
    N = F if n is None else int(n)
    if N <= 0:
        raise ValueError("ifft: n 必须 > 0，收到 %r" % (n,))
    if F != N:
        raise ValueError("ifft: 频谱长度 F=%d 与 n=%d 不一致" % (F, N))
    base = _inverse_base_scale(norm, N)
    if getattr(spec, "device", "cpu") == "cuda" and M > 0:
        # R239: 原生 radix-2 逆 FFT（full，取实部）；否则回退逆 DFT 基 matmul
        from .native_kernels import ifft_packed as _native_ifft_packed
        _nd = len(tuple(spec.shape)) - 1
        _perm = order + [_nd]
        _sp = spec.permute(*_perm).reshape(M, F, 2)
        _res = _native_ifft_packed(_sp, N, False, base)
        if _res is not None:
            return _restore_axes(_res.reshape(*(lead + (N,))), nd, target, order, pair=False)
    cos_i, sin_i = _get_inverse_basis(N, N, False, base, spec.device)
    y = re_p.reshape(M, F) @ cos_i - im_p.reshape(M, F) @ sin_i
    y = y.reshape(*(lead + (N,)))
    return _restore_axes(y, nd, target, order, pair=False)


# ─────────────────────────── STFT / iSTFT ───────────────────────────


def _window_np(window, wl, name):
    """取 1-D float32 numpy 窗口（None→矩形窗）；兼容 ORV Tensor / torch.Tensor / numpy / list。"""
    if window is None:
        return np.ones(int(wl), np.float32)
    if isinstance(window, Tensor):
        w_np = np.asarray(window.to_numpy() if getattr(window, "device", "cpu") == "cuda"
                          else window.data, np.float32).reshape(-1)
    elif hasattr(window, "detach"):            # 兼容 torch.Tensor 作为窗口常量传入
        w_np = np.asarray(window.detach().cpu().numpy(), np.float32).reshape(-1)
    else:
        w_np = np.asarray(window, np.float32).reshape(-1)
    if w_np.shape[0] != int(wl):
        raise ValueError("%s: window 需要长度 win_length=%d 的 1-D 张量，收到 shape=%s"
                         % (name, int(wl), tuple(w_np.shape)))
    return w_np


_WINDOW_PAD_CACHE = {}
_MEL_HANN_CACHE = {}
_MEL_FB_CACHE = {}
_ISTFT_DEN_CACHE = {}
_ISTFT_DEN_NP_CACHE = {}


def _istft_den_np(Tn, w_np, hop):
    """窗口² 重叠相加分母（numpy，float32，按 Tn/hop/窗内容缓存）；用于 iSTFT 的 NOLA 校验。"""
    key = (int(Tn), int(hop), w_np.tobytes())
    hit = _ISTFT_DEN_NP_CACHE.get(key)
    if hit is not None:
        return hit
    Tn = int(Tn)
    hop = int(hop)
    K = int(w_np.shape[0])
    full = (Tn - 1) * hop + K
    w2 = np.asarray(w_np, np.float64) ** 2
    den = np.zeros(full, np.float64)
    J = (K + hop - 1) // hop
    for j in range(J):
        wj = min(hop, K - j * hop)
        seg = w2[j * hop:j * hop + wj]
        for t in range(Tn):
            st = (t + j) * hop
            den[st:st + wj] += seg
    den = den.astype(np.float32)
    if len(_ISTFT_DEN_NP_CACHE) < 16:
        _ISTFT_DEN_NP_CACHE[key] = den
    return den


def _window_padded(window, win_length, n_fft, device, name):
    """按 torch 语义把窗居中零填充到 n_fft：left=(n_fft-win_length)//2，right=剩余。"""
    nf = int(n_fft)
    wl = nf if win_length is None else int(win_length)
    if wl < 1 or wl > nf:
        raise ValueError("%s: win_length=%d 必须在 [1, n_fft=%d] 内" % (name, wl, nf))
    w_np = _window_np(window, wl, name)
    if wl < nf:
        left = (nf - wl) // 2
        right = nf - wl - left
        w_np = np.pad(w_np, (left, right))
    if isinstance(window, Tensor) and getattr(window, "requires_grad", False):
        return _const(w_np, device)
    # R239: 常量窗（None/无梯度）按内容缓存设备张量，避免每次调用重复 H2D
    key = (int(nf), int(wl), str(device), w_np.tobytes())
    hit = _WINDOW_PAD_CACHE.get(key)
    if hit is not None:
        return hit
    t = _const(w_np, device)
    if len(_WINDOW_PAD_CACHE) < 32:
        _WINDOW_PAD_CACHE[key] = t
    return t


def stft(input, n_fft=400, hop_length=None, win_length=None, window=None,
         center=True, pad_mode="reflect", normalized=False, onesided=True,
         return_complex=False):
    """短时傅里叶变换（对齐 torch.stft，但输出实数打包 [..., F, T, 2]）。

    参数语义与 torch.stft 一致：
      n_fft / hop_length(=n_fft//4) / win_length(=n_fft) / window(None→矩形窗) /
      center(两侧各 pad n_fft//2) / pad_mode("reflect"|"constant"|"replicate"|"circular") /
      normalized(谱乘 1/sqrt(n_fft)) / onesided(True→F=n_fft//2+1；False→F=n_fft)。
    注意：ORV 无 complex dtype；`return_complex=True` 会报 NotImplementedError。
    输出最后一维 `[..., 0]=real, [..., 1]=imag`；幅值用 `stft_mag`，功率用 `stft_power`。
    """
    if return_complex:
        raise NotImplementedError("stft: ORV 没有 complex dtype；用默认 return_complex=False "
                                  "返回实数打包 [..., F, T, 2]（[...,0]=real, [...,1]=imag）")
    x = _as_tensor(input)
    nd = len(tuple(x.shape))
    if nd < 1:
        raise ValueError("stft 需要至少 1 维输入 [..., L]")
    nf = int(n_fft)
    if nf <= 0:
        raise ValueError("stft: n_fft 必须 > 0，收到 %r" % (n_fft,))
    wl = nf if win_length is None else int(win_length)
    hl = (nf // 4) if hop_length is None else int(hop_length)
    if hl <= 0:
        raise ValueError("stft: hop_length 必须 > 0，收到 %r" % (hop_length,))
    if pad_mode not in ("constant", "reflect", "replicate", "circular"):
        raise ValueError("stft: pad_mode 只支持 constant/reflect/replicate/circular，收到 %r"
                         % (pad_mode,))
    L = int(x.shape[-1])
    lead = tuple(int(s) for s in x.shape[:-1])
    B = _prod(lead)
    X = x.reshape(B, L)
    pad = nf // 2 if center else 0
    if getattr(x, "device", "cpu") == "cuda" and B > 0 and L > 0:
        # R240: 融合原生 STFT（pad 映射+分帧+加窗+FFT+[B,F,T,2] 输出布局）；不适用回退旧链路
        from .native_kernels import stft_forward as _native_stft
        _wp0 = _window_padded(window, wl, nf, x.device, "stft")
        _spec0 = _native_stft(X, _wp0, nf, hl, pad, pad_mode, onesided,
                              _forward_scale("ortho" if normalized else "backward", nf))
        if _spec0 is not None:
            return _spec0.reshape(*(lead + (int(_spec0.shape[1]), int(_spec0.shape[2]), 2)))
    if pad > 0:
        from . import pad as _pad
        X = _pad(X, (pad, pad), mode=pad_mode, value=0.0)
    Lp = int(X.shape[-1])
    if Lp < nf:
        raise ValueError("stft: 输入长度（含 center pad）%d < n_fft=%d，无法分帧" % (Lp, nf))
    from . import unfold as _unfold
    frames = _unfold(X, 1, nf, hl)                       # [B, T, n_fft]
    wp = _window_padded(window, wl, nf, x.device, "stft")  # [n_fft] on device
    frames = frames * wp.reshape(1, 1, nf)
    if onesided:
        spec = rfft(frames, n=nf, dim=-1, norm="ortho" if normalized else "backward")
    else:
        spec = fft(frames, n=nf, dim=-1, norm="ortho" if normalized else "backward")
    # [B,T,F,2] → [B,F,T,2]
    F = int(spec.shape[2])
    Tn = int(spec.shape[1])
    spec = spec.permute(0, 2, 1, 3)
    out = spec.reshape(*(lead + (F, Tn, 2)))
    return out


def stft_mag(input, n_fft=400, hop_length=None, win_length=None, window=None,
             center=True, pad_mode="reflect", normalized=False, onesided=True):
    """幅值谱 |STFT|：形状 [..., F, T]（= torch.stft(...).abs()）。"""
    s = stft(input, n_fft=n_fft, hop_length=hop_length, win_length=win_length,
             window=window, center=center, pad_mode=pad_mode,
             normalized=normalized, onesided=onesided)
    if getattr(s, "device", "cpu") == "cuda":
        # R239: 原生功率/幅值后处理（单内核 fwd/bwd，替代 unpack+乘+加/开方编排）
        from .native_kernels import spectrum_power as _native_spec_power
        _res = _native_spec_power(s, True)
        if _res is not None:
            return _res
    re, im = _unpack_pair(s, "stft_mag")
    return (re * re + im * im).sqrt()


def stft_power(input, n_fft=400, hop_length=None, win_length=None, window=None,
               center=True, pad_mode="reflect", normalized=False, onesided=True):
    """功率谱 |STFT|^2：形状 [..., F, T]（= torch.stft(...).abs()**2）。"""
    s = stft(input, n_fft=n_fft, hop_length=hop_length, win_length=win_length,
             window=window, center=center, pad_mode=pad_mode,
             normalized=normalized, onesided=onesided)
    if getattr(s, "device", "cpu") == "cuda":
        from .native_kernels import spectrum_power as _native_spec_power
        _res = _native_spec_power(s, False)
        if _res is not None:
            return _res
    re, im = _unpack_pair(s, "stft_power")
    return re * re + im * im


def _overlap_add(frames, hop):
    """分块重叠相加：frames [B,T,K] → [B, (T-1)*hop + K]。

    out[t*hop + j*hop + r] += frames[t, j*hop + r]（j 为块号，r < hop）。
    仅 ceil(K/hop) 次 pad+加（不是逐帧循环），内存轻、可微。
    """
    B, Tn, K = (int(frames.shape[0]), int(frames.shape[1]), int(frames.shape[2]))
    h = int(hop)
    if getattr(frames, "device", "cpu") == "cuda":
        # R238: 原生 overlap-add 内核（fwd 求和 + 确定性 gather 反向），替代 J 次 pad+add 编排
        from .native_kernels import overlap_add as _native_oa
        _res = _native_oa(frames, h)
        if _res is not None:
            return _res
    J = (K + h - 1) // h
    Q = Tn - 1 + J
    L_out = (Tn - 1) * h + K
    from . import pad as _pad
    acc = None
    for j in range(J):
        wj = min(h, K - j * h)
        seg = frames[:, :, j * h:j * h + wj]              # [B,T,wj]
        if wj < h:
            seg = _pad(seg, (0, h - wj), mode="constant", value=0.0)
        term = _pad(seg, (0, 0, j, J - 1 - j), mode="constant", value=0.0)  # [B,Q,h]
        acc = term if acc is None else acc + term
    out = acc.reshape(B, Q * h)
    if Q * h > L_out:
        from . import narrow as _narrow
        out = _narrow(out, 1, 0, L_out)
    return out


def istft(input, n_fft=400, hop_length=None, win_length=None, window=None,
          center=True, normalized=False, onesided=None, length=None):
    """逆 STFT（重叠相加）→ 实数波形 [..., L]。对齐 torch.istft。

    input: 实数打包 [..., F, T, 2]，或二元组 (real, imag)（各 [..., F, T]）。
    window 必须与正向 stft 用的一致（None→矩形窗；常用 hann_window(n_fft)）。
    length: 目标输出长度；短则裁剪，长则尾部补零（与 torch.istft 一致）。
    """
    if isinstance(input, (tuple, list)) and len(input) == 2:
        re_t = _as_tensor(input[0])
        im_t = _as_tensor(input[1])
        if tuple(int(s) for s in re_t.shape) != tuple(int(s) for s in im_t.shape):
            raise ValueError("istft: real/imag 形状不一致 %s vs %s"
                             % (tuple(re_t.shape), tuple(im_t.shape)))
        spec_shape = tuple(int(s) for s in re_t.shape)
        spec = _pack_pair(re_t, im_t)
    else:
        spec = _as_tensor(input)
        re_t, im_t = _unpack_pair(spec, "istft")
        spec_shape = tuple(int(s) for s in re_t.shape)
    if len(spec_shape) < 2:
        raise ValueError("istft: 频谱需要至少 [F, T]，收到 shape=%s" % (spec_shape,))
    F, Tn = int(spec_shape[-2]), int(spec_shape[-1])
    lead = spec_shape[:-2]
    nf = int(n_fft)
    if nf <= 0:
        raise ValueError("istft: n_fft 必须 > 0，收到 %r" % (n_fft,))
    wl = nf if win_length is None else int(win_length)
    hl = (nf // 4) if hop_length is None else int(hop_length)
    if hl <= 0:
        raise ValueError("istft: hop_length 必须 > 0，收到 %r" % (hop_length,))
    if onesided is None:
        if F == nf // 2 + 1:
            one = True
        elif F == nf:
            one = False
        else:
            raise ValueError("istft: 无法从 F=%d 与 n_fft=%d 推断 onesided；请显式传 onesided"
                             % (F, nf))
    else:
        one = bool(onesided)
        want = nf // 2 + 1 if one else nf
        if F != want:
            raise ValueError("istft: onesided=%s 时 F 应为 %d，收到 F=%d" % (one, want, F))
    B = _prod(lead)
    # R241: 融合原生 iSTFT（帧级逆 FFT + overlap-add/NOLA 归一；常量窗，一次自定义 autograd）
    if getattr(spec, "device", "cpu") == "cuda" and B > 0 and Tn > 0:
        _pad0 = nf // 2 if center else 0
        _full0 = (Tn - 1) * hl + nf
        if length is not None:
            _L0 = int(length)
            if _L0 < 0:
                raise ValueError("istft: length 必须 >= 0，收到 %r" % (length,))
            _start0 = _pad0
            _seg_end0 = min(_start0 + _L0, _full0)
            _ok0 = (_L0 > 0 and _start0 <= _full0)
        else:
            if _pad0 > 0 and _full0 < 2 * _pad0:
                raise ValueError("istft: 输出长度 %d < 2*(n_fft//2)=%d，无法 center 裁剪"
                                 % (_full0, 2 * _pad0))
            _start0 = _pad0
            _L0 = (_full0 - 2 * _pad0) if _pad0 > 0 else _full0
            _seg_end0 = (_full0 - _pad0) if _pad0 > 0 else _full0
            _ok0 = _L0 > 0
        if _ok0:
            _w_np0 = _window_np(window, wl, "istft")
            if wl < nf:
                _left0 = (nf - wl) // 2
                _w_np0 = np.pad(_w_np0, (_left0, nf - wl - _left0))
            _den_np0 = _istft_den_np(Tn, _w_np0, hl)
            if _seg_end0 > _start0 and float(_den_np0[_start0:_seg_end0].min()) <= 0.0:
                if length is not None:
                    raise ValueError("istft: 窗重叠相加后有 0 值（NOLA 条件不满足）。修法：检查 window / "
                                     "hop_length / center")
                raise ValueError("istft: 窗重叠相加后有 0 值（NOLA 条件不满足）。修法：检查 window / "
                                 "hop_length / center（例如 center=False + hann 窗在端点=0 无重叠）")
            from .native_kernels import istft_core as _native_istft
            _wp0 = _window_padded(window, wl, nf, spec.device, "istft")
            _base0 = _inverse_base_scale("ortho" if normalized else "backward", nf)
            _res0 = _native_istft(spec.reshape(B, F, Tn, 2), _wp0, nf, hl, one,
                                  _base0, _start0, _full0, _L0)
            if _res0 is not None:
                return _res0.reshape(*(lead + (_L0,)))
    re2 = re_t.reshape(B, F, Tn)
    im2 = im_t.reshape(B, F, Tn)
    # 逆变换：[B,F,T] → 帧 [B,T,n_fft]
    base = _inverse_base_scale("ortho" if normalized else "backward", nf)
    if one:
        cos_i, sin_i = _get_inverse_basis(nf, F, True, base, spec.device)
    else:
        cos_i, sin_i = _get_inverse_basis(nf, F, False, base, spec.device)
    # [B*T,F] @ [F,n_fft]
    re3 = re2.permute(0, 2, 1).reshape(B * Tn, F)
    im3 = im2.permute(0, 2, 1).reshape(B * Tn, F)
    frames_time = (re3 @ cos_i - im3 @ sin_i).reshape(B, Tn, nf)
    wp = _window_padded(window, wl, nf, spec.device, "istft")   # [n_fft]
    w2 = wp * wp
    # 分子：ifft 帧 × window 做重叠相加；分母：window² 重叠相加（NOLA 归一化）
    num = _overlap_add(frames_time * wp.reshape(1, 1, nf), hl)
    # R239: 分母只依赖常量窗/形状（与 spec 无关），按窗内容+形状缓存设备端分母与 numpy 值，
    # 避免每次重复造 ones_frames + overlap_add + D2H NOLA 校验；窗需要梯度时不缓存。
    den = None
    den_np = None
    den_key = None
    if not (isinstance(window, Tensor) and getattr(window, "requires_grad", False)):
        _w_np = _window_np(window, wl, "istft")
        if wl < nf:
            _left = (nf - wl) // 2
            _w_np = np.pad(_w_np, (_left, nf - wl - _left))
        den_key = (int(Tn), int(nf), int(hl), str(spec.device), _w_np.tobytes())
        hit = _ISTFT_DEN_CACHE.get(den_key)
        if hit is not None:
            den, den_np = hit
    if den is None:
        from . import zeros as _zeros, ones as _ones
        ones_frames = _ones(1, Tn, nf, device=spec.device) * w2.reshape(1, 1, nf)
        den = _overlap_add(ones_frames, hl)
        if den_key is not None:
            den_np = np.asarray(den.to_numpy())
            if len(_ISTFT_DEN_CACHE) < 16:
                _ISTFT_DEN_CACHE[den_key] = (den, den_np)
    pad = nf // 2 if center else 0
    full = int(num.shape[1])
    if length is not None:
        L = int(length)
        if L < 0:
            raise ValueError("istft: length 必须 >= 0，收到 %r" % (length,))
        # torch.istft 语义：给 length 时输出 = 重叠相加全长从 pad 起取 length
        # （不是先对称 center 裁剪再补零）；超出全长部分尾部补零。
        start = pad
        end = start + L
        if end <= full:
            num_c = num[:, start:end]
            den_c = den[:, start:end]
        else:
            num_c = num[:, start:full]
            den_c = den[:, start:full]
        if den_c.shape[1] > 0:
            _dmin = float(den_np[:, start:min(end, full)].min()) if den_np is not None \
                else float(den_c.to_numpy().min())
            if _dmin <= 0.0:
                raise ValueError("istft: 窗重叠相加后有 0 值（NOLA 条件不满足）。修法：检查 window / "
                                 "hop_length / center")
        out = num_c / den_c if den_c.shape[1] > 0 else num_c
        if end > full:
            from . import pad as _pad
            out = _pad(out, (0, end - full), mode="constant", value=0.0)
    else:
        if pad > 0:
            if full < 2 * pad:
                raise ValueError("istft: 输出长度 %d < 2*(n_fft//2)=%d，无法 center 裁剪"
                                 % (full, 2 * pad))
            num = num[:, pad:full - pad]
            den = den[:, pad:full - pad]
        _l = pad if pad > 0 else 0
        _r = (full - pad) if pad > 0 else full
        _dmin = float(den_np[:, _l:_r].min()) if den_np is not None else float(den.to_numpy().min())
        if _dmin <= 0.0:
            raise ValueError("istft: 窗重叠相加后有 0 值（NOLA 条件不满足）。修法：检查 window / "
                             "hop_length / center（例如 center=False + hann 窗在端点=0 无重叠）")
        out = num / den                                 # [B, L]，广播除
    return out.reshape(*(lead + (int(out.shape[1]),)))


# ─────────────────────────── Mel 频谱 ───────────────────────────


def hz_to_mel(freq, mel_scale="htk"):
    """频率(Hz) → mel（torchaudio 公式：HTK 2595*log10(1+f/700)；Slaney 分段线性/对数）。"""
    if mel_scale not in ("htk", "slaney"):
        raise ValueError("mel_scale 只支持 'htk' | 'slaney'，收到 %r" % (mel_scale,))
    scalar = np.isscalar(freq)
    f = np.asarray(freq, dtype=np.float64)
    if mel_scale == "htk":
        out = 2595.0 * np.log10(1.0 + f / 700.0)
    else:
        f_min = 0.0
        f_sp = 200.0 / 3.0
        mels = (f - f_min) / f_sp
        min_log_hz = 1000.0
        min_log_mel = (min_log_hz - f_min) / f_sp
        logstep = math.log(6.4) / 27.0
        hi = f >= min_log_hz
        out = np.where(hi, min_log_mel + np.log(np.where(hi, f, 1.0) / min_log_hz) / logstep, mels)
    return float(out) if scalar else out


def mel_to_hz(mels, mel_scale="htk"):
    """mel → 频率(Hz)（torchaudio 公式：HTK 700*(10^(m/2595)-1)；Slaney 分段逆变换）。"""
    if mel_scale not in ("htk", "slaney"):
        raise ValueError("mel_scale 只支持 'htk' | 'slaney'，收到 %r" % (mel_scale,))
    scalar = np.isscalar(mels)
    m = np.asarray(mels, dtype=np.float64)
    if mel_scale == "htk":
        out = 700.0 * (10.0 ** (m / 2595.0) - 1.0)
    else:
        f_min = 0.0
        f_sp = 200.0 / 3.0
        freqs = f_min + f_sp * m
        min_log_hz = 1000.0
        min_log_mel = (min_log_hz - f_min) / f_sp
        logstep = math.log(6.4) / 27.0
        hi = m >= min_log_mel
        out = np.where(hi, min_log_hz * np.exp(logstep * (m - min_log_mel)), freqs)
    return float(out) if scalar else out


def melscale_fbanks(n_freqs, f_min, f_max, n_mels, sample_rate, norm=None, mel_scale="htk"):
    """三角 Mel 滤波器组 [n_freqs, n_mels]（对齐 torchaudio.functional.melscale_fbanks）。

    norm: None | "slaney"（按带宽面积归一化）；mel_scale: "htk" | "slaney"。
    """
    if norm is not None and norm != "slaney":
        raise ValueError("norm 只支持 None | 'slaney'，收到 %r" % (norm,))
    if mel_scale not in ("htk", "slaney"):
        raise ValueError("mel_scale 只支持 'htk' | 'slaney'，收到 %r" % (mel_scale,))
    nf = int(n_freqs)
    nm = int(n_mels)
    sr = int(sample_rate)
    if nf <= 0 or nm <= 0 or sr <= 0:
        raise ValueError("melscale_fbanks: n_freqs/n_mels/sample_rate 必须 > 0")
    f_min = float(f_min)
    f_max = float(f_max)
    if f_min > f_max:
        raise ValueError("melscale_fbanks: 需要 f_min <= f_max，收到 f_min=%r f_max=%r" % (f_min, f_max))
    all_freqs = np.linspace(0.0, float(sr // 2), nf)
    m_pts = np.linspace(hz_to_mel(f_min, mel_scale), hz_to_mel(f_max, mel_scale), nm + 2)
    f_pts = np.asarray(mel_to_hz(m_pts, mel_scale), dtype=np.float64)
    f_diff = f_pts[1:] - f_pts[:-1]
    slopes = f_pts[None, :] - all_freqs[:, None]
    down = (-slopes[:, :-2]) / f_diff[:-1]
    up = slopes[:, 2:] / f_diff[1:]
    fb = np.maximum(0.0, np.minimum(down, up))
    if norm == "slaney":
        enorm = 2.0 / (f_pts[2:nm + 2] - f_pts[:nm])
        fb = fb * enorm[None, :]
    return Tensor(np.ascontiguousarray(fb.astype(np.float32)))


def mel_spectrogram(waveform, sample_rate=16000, n_fft=400, win_length=None,
                    hop_length=None, f_min=0.0, f_max=None, n_mels=128,
                    window=None, power=2.0, normalized=False, center=True,
                    pad_mode="reflect", onesided=True, norm=None, mel_scale="htk"):
    """Mel 功率谱 [..., n_mels, T]（对齐 torchaudio.transforms.MelSpectrogram）。

    window=None → hann_window(win_length, periodic=True)（与 torchaudio 默认一致）。
    hop_length=None → win_length // 2（torchaudio 默认，不是 torch.stft 的 n_fft//4）。
    power=2.0 → 功率谱；power=1.0 → 幅值；其它 → |STFT|**power。
    f_max=None → sample_rate//2；norm/mel_scale 同 melscale_fbanks。
    normalized 对齐 torchaudio：False | True/"window"（÷sqrt(sum(window²))，按窗能量归一）|
    "frame_length"（÷sqrt(n_fft)，即 torch.stft(normalized=True)）。
    """
    x = _as_tensor(waveform)
    if len(tuple(x.shape)) < 1:
        raise ValueError("mel_spectrogram 需要至少 1 维输入 [..., L]")
    sr = int(sample_rate)
    nf = int(n_fft)
    wl = nf if win_length is None else int(win_length)
    hl = (wl // 2) if hop_length is None else int(hop_length)
    if window is None:
        _wkey = (int(wl), str(x.device))
        _whit = _MEL_HANN_CACHE.get(_wkey)
        if _whit is None:
            w_np = np.asarray(hann_window(wl, periodic=True).to_numpy(), np.float32)
            wnorm = float(np.sqrt(np.sum(np.asarray(w_np, np.float64) ** 2)))
            w = _const(w_np, x.device)
            if len(_MEL_HANN_CACHE) < 32:
                _MEL_HANN_CACHE[_wkey] = (w, wnorm)
        else:
            w, wnorm = _whit
    else:
        w_np = _window_np(window, wl, "mel_spectrogram")
        w = _const(w_np, x.device)
        wnorm = float(np.sqrt(np.sum(np.asarray(w_np, np.float64) ** 2)))
    # torchaudio 的 normalized 语义：True/"window" → 按窗能量归一；"frame_length" → 1/sqrt(n_fft)
    if normalized is True or normalized == "window":
        frame_norm, window_norm = False, True
    elif normalized == "frame_length":
        frame_norm, window_norm = True, False
    elif normalized is False or normalized is None:
        frame_norm, window_norm = False, False
    else:
        raise ValueError("mel_spectrogram: normalized 只支持 False | True | 'window' | "
                         "'frame_length'，收到 %r" % (normalized,))
    if onesided:
        n_freqs = nf // 2 + 1
    else:
        n_freqs = nf
    fm = float(sample_rate // 2) if f_max is None else float(f_max)
    _fbkey = (int(n_freqs), float(f_min), fm, int(n_mels), sr, norm, mel_scale, str(x.device))
    fb = _MEL_FB_CACHE.get(_fbkey)
    if fb is None:
        fb = melscale_fbanks(n_freqs, float(f_min), fm, int(n_mels), sr,
                             norm=norm, mel_scale=mel_scale)
        if getattr(fb, "device", "cpu") != str(x.device):
            fb = fb.to(x.device)
        if len(_MEL_FB_CACHE) < 32:
            _MEL_FB_CACHE[_fbkey] = fb
    pw = float(power)
    if pw == 2.0:
        spec = stft_power(x, n_fft=nf, hop_length=hl, win_length=wl, window=w,
                          center=center, pad_mode=pad_mode, normalized=frame_norm,
                          onesided=onesided)
        if window_norm:
            spec = spec * (1.0 / (wnorm * wnorm))
    elif pw == 1.0:
        spec = stft_mag(x, n_fft=nf, hop_length=hl, win_length=wl, window=w,
                        center=center, pad_mode=pad_mode, normalized=frame_norm,
                        onesided=onesided)
        if window_norm:
            spec = spec * (1.0 / wnorm)
    else:
        spec = stft_mag(x, n_fft=nf, hop_length=hl, win_length=wl, window=w,
                        center=center, pad_mode=pad_mode, normalized=frame_norm,
                        onesided=onesided)
        if window_norm:
            spec = spec * (1.0 / wnorm)
        spec = spec ** pw
    F = int(spec.shape[-2])
    Tn = int(spec.shape[-1])
    lead = tuple(int(s) for s in spec.shape[:-2])
    M = _prod(lead)
    if getattr(spec, "device", "cpu") == "cuda" and M > 0:
        # R239: 原生 Mel 投影（单内核 fwd/bwd，替代 permute/reshape + matmul 编排）
        from .native_kernels import mel_project as _native_mel_project
        _mel = _native_mel_project(spec.reshape(M, F, Tn), fb)
        if _mel is not None:
            return _mel.reshape(*(lead + (int(n_mels), Tn)))
    s2 = spec.reshape(M, F, Tn).permute(0, 2, 1).reshape(M * Tn, F)
    mel = (s2 @ fb).reshape(M, Tn, int(n_mels)).permute(0, 2, 1)   # [M, n_mels, T]
    return mel.reshape(*(lead + (int(n_mels), Tn)))


# ─────────────────────── dB scale（R231；对齐 torchaudio.transforms.AmplitudeToDB） ───────────────────────


def _db_scale(x, multiplier, amin, top_db, ref):
    from . import clamp as _clamp, log10 as _log10, amax as _amax, relu as _relu
    x = _as_tensor(x)
    amin = float(amin)
    ref = float(ref)
    if amin <= 0.0:
        raise ValueError("amplitude_to_db/power_to_db: amin 必须 > 0，收到 %r" % (amin,))
    if top_db is not None and float(top_db) < 0.0:
        raise ValueError("amplitude_to_db/power_to_db: top_db 必须 >= 0，收到 %r" % (top_db,))
    # 与 torchaudio.amplitude_to_DB / librosa 一致：先 clamp 到 amin，再乘 multiplier
    # log10(max(x, amin)) - multiplier*log10(max(amin, ref))
    xc = _clamp(x, min=amin)
    db = _log10(xc) * float(multiplier) - float(multiplier * math.log10(max(amin, ref)))
    if top_db is not None:
        mx = _amax(db)
        floor = mx - float(top_db)
        # max(db, floor)；用 relu 组合使 floor（依赖 amax）的梯度也按 torch.max 语义回流
        db = db + _relu(floor - db)
    return db


def amplitude_to_db(x, amin=1e-10, top_db=None, ref=1.0):
    """幅度 → dB：20*log10(max(x, amin)) - 20*log10(max(amin, ref))；top_db 截断相对峰值。

    对齐 `torchaudio.transforms.AmplitudeToDB(stype="magnitude", top_db=...)`（top_db=None 默认）。
    """
    return _db_scale(x, 20.0, amin, top_db, ref)


def power_to_db(x, amin=1e-10, top_db=None, ref=1.0):
    """功率 → dB：10*log10(max(x, amin)) - 10*log10(max(amin, ref))；对齐 AmplitudeToDB(stype="power")。"""
    return _db_scale(x, 10.0, amin, top_db, ref)


def db_to_amplitude(x, ref=1.0, power=0.5):
    """dB → 幅度/功率：ref * (10^(x/10))^power（torchaudio DB_to_amplitude）。"""
    x = _as_tensor(x)
    # 10^(x/10) = exp(x * ln(10) / 10)；再取 power
    return (x * (0.1 * math.log(10.0) * float(power))).exp() * float(ref)


def db_to_power(x, ref=1.0):
    """dB → 功率：ref * 10^(x/10)（= db_to_amplitude(..., power=1.0)）。"""
    return db_to_amplitude(x, ref=ref, power=1.0)
