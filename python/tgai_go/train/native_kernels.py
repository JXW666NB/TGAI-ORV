# -*- coding: utf-8 -*-
"""R233 — 原生 CUDA 内核抽象层 + 第一批原生算子内核（elementwise / pooling / extreme reduce）。

## 为什么有这个文件（内核抽象）

之前 R226–R231 的算子多为「组合已有算子」或「CUDA 上 host numpy 回退」：
  * 一元激活（hardsigmoid/hardswish/relu6/softsign/threshold/...）在 CUDA 上 D2H→numpy→H2D，
    1M 元素 ~8–21 ms（torch ~0.14 ms，100×+）；
  * max_pool2d/3d 靠 `to_numpy()` 取 argmax → 在 1M 级张量上 24 ms（torch 0.17 ms）；
  * amax/amin 整体 host 回退；
  * 池化里有些走 slice+stack+sum 组合，正确但比原生慢数倍到数十倍。

本轮起建立**原生内核抽象**，规则：
  1. **声明式**：一元算子只写 `UnaryKernelSpec(name, fwd_expr, bwd_expr, params)`；
     `generate_unary_source()` 自动生成标量 + float4 向量化 fwd/bwd 内核（块 256、尾部标量处理），
     保证所有逐元素算子在同一水平线上，不一个个手抄。
  2. **独立 NVRTC 模块 + 懒编译**：每组内核（ewise / pool / reduce）是独立 CUDA 源，经
     `CudaRuntime._load_optional_module()` 编译加载（cubin 优先、逐级 arch 降级），
     不污染主模块、不增加引擎启动编译时间；`NativeKernels` 统一缓存模块/函数句柄/发射。
  3. **约定固定**：`extern "C" __global__` 内核名以 `r233_` 前缀（避免与主模块及插件重名）；
     Python 侧统一 grid/block、ctypes 参数表与 autograd 包装；CUDA 侧只接受连续 f32 GpuBuf
     （ORV CUDA 张量经 permute/reshape 均为连续物化缓冲）。
  4. **可回退、可观测**：`TG_NO_NATIVE=1` 可整组关闭（A/B 对拍）；模块编译/加载失败时
     `unary()/pool*/extreme()` 返回 None，调用方回退旧实现并 stderr 提示一次；
     `native_status()` 暴露已加载组与已发射内核名，测试用它确认走的是原生路径。
  5. **数值对齐**：边界点按 torch 2.13 语义：hardsigmoid/hardswish/relu6/hardtanh 边界梯度 0，
     hardswish x=+3 梯度 1；max/adaptive_max 并列取窗口 row-major 第一个最大值（同 numpy/torch CPU）；
     amax/amin 梯度落到第一个极值位置（与 ORV CPU 语义一致）。

## 覆盖（R233）

  * 一元逐元素（fwd+bwd 原生，float4 向量化）：
    relu6, hardsigmoid, hardswish, softsign, reciprocal, threshold(thr,value),
    hardtanh(lo,hi), hardshrink(lambd), softshrink(lambd), celu(alpha),
    logsigmoid, tanhshrink
  * 固定池化原生内核（fwd+bwd，支持 stride/padding/ceil_mode/count_include_pad/divisor_override）：
    avg_pool2d, max_pool2d, avg_pool3d, max_pool3d（1D 经 H=1 视图复用 2D 内核）
  * 自适应池化原生内核（fwd+bwd）：adaptive_avg_pool2d/3d, adaptive_max_pool2d/3d
    （1D 经 H=1 视图复用 2D）
  * 极值归约原生内核：amax/amin（dim=None / 任意 dim / keepdim）——
    `rowwise_min`（与既有 `rowwise_max` 对称）+ 通用 axis 内核。

调用入口（供算子实现模块使用；均返回 None 表示「不可用/不适用，请回退」）：
    native_ready() -> bool
    unary(name, x, **params) -> Tensor | None
    pool2d(x, mode, kernel, stride, padding, count_include_pad, divisor_override, ceil_mode)
    pool3d(...)
    adaptive_pool2d(x, out_h, out_w, mode) / adaptive_pool3d(x, out_d, out_h, out_w, mode)
    extreme(x, dim, keepdim, is_max) -> Tensor | None
    native_status() -> dict
"""
import ctypes
import os
import sys
from dataclasses import dataclass

import numpy as np

from . import Tensor, _as_tensor, _cuda, _acc

__all__ = [
    "UnaryKernelSpec", "UNARY_SPECS", "NativeKernels", "native_ready",
    "native_status", "unary", "pool1d", "pool2d", "pool3d", "adaptive_pool2d",
    "adaptive_pool3d", "extreme", "conv2d", "instance_norm",
    "pad", "unfold", "glu", "bicubic2d", "conv_transpose1d", "overlap_add",
    "fft_real", "ifft_packed", "spectrum_power", "mel_project", "stft_forward",
    "slice_axis_fwd", "slice_axis_bwd", "istft_core",
]

_NATIVE_ENV = "TG_NO_NATIVE"
_PREFIX = "r233_"

# ═══════════════════════════════════════════════════════════════════════════
# 1. 一元逐元素内核：声明式 spec → 生成标量 + float4 向量化 fwd/bwd 内核
# ═══════════════════════════════════════════════════════════════════════════


@dataclass(frozen=True)
class UnaryKernelSpec:
    """一元算子内核声明。

    fwd: C 表达式（x 为输入值；可引用 params 中的标量名）
    bwd: C 表达式（x 为输入值，g 为上游梯度；∂L/∂x = bwd）
    params: 以固定顺序追加在指针之后的 float 标量参数名（fwd/bwd 同序）
    """
    name: str
    fwd: str
    bwd: str
    params: tuple = ()


UNARY_SPECS = {
    "relu6": UnaryKernelSpec(
        "relu6",
        "(x <= 0.0f ? 0.0f : (x >= 6.0f ? 6.0f : x))",
        "((x > 0.0f && x < 6.0f) ? g : 0.0f)"),
    "hardsigmoid": UnaryKernelSpec(
        "hardsigmoid",
        "(x <= -3.0f ? 0.0f : (x >= 3.0f ? 1.0f : ((x + 3.0f) * (1.0f / 6.0f))))",
        "((x > -3.0f && x < 3.0f) ? (g * (1.0f / 6.0f)) : 0.0f)"),
    "hardswish": UnaryKernelSpec(
        "hardswish",
        "(x <= -3.0f ? 0.0f : (x >= 3.0f ? x : (x * (x + 3.0f) * (1.0f / 6.0f))))",
        "(x <= -3.0f ? 0.0f : (x >= 3.0f ? g : (g * (2.0f * x + 3.0f) * (1.0f / 6.0f))))"),
    "softsign": UnaryKernelSpec(
        "softsign",
        "(x / (1.0f + fabsf(x)))",
        "(g / ((1.0f + fabsf(x)) * (1.0f + fabsf(x))))"),
    "reciprocal": UnaryKernelSpec(
        "reciprocal",
        "(1.0f / x)",
        "(-g / (x * x))"),
    "threshold": UnaryKernelSpec(
        "threshold",
        "((x > thr) ? x : value)",
        "((x > thr) ? g : 0.0f)",
        ("thr", "value")),
    "hardtanh": UnaryKernelSpec(
        "hardtanh",
        "(x < lo ? lo : (x > hi ? hi : x))",
        "((x > lo && x < hi) ? g : 0.0f)",
        ("lo", "hi")),
    "hardshrink": UnaryKernelSpec(
        "hardshrink",
        "(fabsf(x) > lambd ? x : 0.0f)",
        "(fabsf(x) > lambd ? g : 0.0f)",
        ("lambd",)),
    "softshrink": UnaryKernelSpec(
        "softshrink",
        "(x > lambd ? (x - lambd) : (x < -lambd ? (x + lambd) : 0.0f))",
        "((x > lambd || x < -lambd) ? g : 0.0f)",
        ("lambd",)),
    "celu": UnaryKernelSpec(
        "celu",
        "(x > 0.0f ? x : (alpha * (expf(x / alpha) - 1.0f)))",
        "(x > 0.0f ? g : (g * expf(x / alpha)))",
        ("alpha",)),
    "logsigmoid": UnaryKernelSpec(
        "logsigmoid",
        "(x > 0.0f ? (-log1pf(expf(-x))) : (x - log1pf(expf(x))))",
        "(g / (1.0f + expf(x)))"),
    "tanhshrink": UnaryKernelSpec(
        "tanhshrink",
        "(x - tanhf(x))",
        # d/dx (x - tanh x) = 1 - sech²x = tanh²x
        "(g * tanhf(x) * tanhf(x))"),
}

_UNARY_HELPERS = r"""
__device__ __forceinline__ float r233_absf(float x) { return fabsf(x); }
"""


def _gen_unary_source(spec):
    """生成一个一元算子的 4 个内核（标量/vec4 × fwd/bwd）。

    约定：
      fwd(a, [params...], c, n)
      bwd(a, g, [params...], c, n)
      返回的 c 为新分配缓冲；a/g/c 均连续 f32。
      vec4 版本用 float4 读写主体（n>>2 个向量），尾部 (n&3) 个元素由 block 0 前几个线程标量处理；
      调用方只在 n%4==0 且指针 16B 对齐时发射 vec4 版本（否则标量版覆盖全部 n）。
    """
    name = spec.name
    psig = "".join(", float %s" % p for p in spec.params)
    fwd = spec.fwd
    bwd = spec.bwd
    out = []
    # ---- fwd scalar ----
    out.append(
        'extern "C" __global__ void %sfwd_%s(const float* __restrict__ a%s, '
        'float* __restrict__ c, int n) {\n'
        '    int i = blockIdx.x * blockDim.x + threadIdx.x;\n'
        '    if (i < n) { float x = a[i]; c[i] = (%s); }\n'
        '}\n' % (_PREFIX, name, psig, fwd))
    # ---- fwd vec4 ----
    out.append(
        'extern "C" __global__ void %sfwd_%s_v4(const float* __restrict__ a%s, '
        'float* __restrict__ c, int n) {\n'
        '    int i = blockIdx.x * blockDim.x + threadIdx.x;\n'
        '    int n4 = n >> 2;\n'
        '    const float4* __restrict__ a4 = reinterpret_cast<const float4*>(a);\n'
        '    float4* __restrict__ c4 = reinterpret_cast<float4*>(c);\n'
        '    if (i < n4) {\n'
        '        float4 v = a4[i]; float4 r; float x;\n'
        '        x = v.x; r.x = (%s);\n'
        '        x = v.y; r.y = (%s);\n'
        '        x = v.z; r.z = (%s);\n'
        '        x = v.w; r.w = (%s);\n'
        '        c4[i] = r;\n'
        '    }\n'
        '    if (blockIdx.x == 0 && threadIdx.x < (unsigned)(n & 3)) {\n'
        '        int j = (n4 << 2) + (int)threadIdx.x;\n'
        '        float x = a[j]; c[j] = (%s);\n'
        '    }\n'
        '}\n' % (_PREFIX, name, psig, fwd, fwd, fwd, fwd, fwd))
    # ---- bwd scalar ----
    out.append(
        'extern "C" __global__ void %sbwd_%s(const float* __restrict__ a, '
        'const float* __restrict__ gp%s, float* __restrict__ c, int n) {\n'
        '    int i = blockIdx.x * blockDim.x + threadIdx.x;\n'
        '    if (i < n) { float x = a[i]; float g = gp[i]; c[i] = (%s); }\n'
        '}\n' % (_PREFIX, name, psig, bwd))
    # 说明：bwd 表达式统一用 x / g；内核里从 gp[i] 读入局部变量 g，避免替换表达式。
    # ---- bwd vec4 ----
    out.append(
        'extern "C" __global__ void %sbwd_%s_v4(const float* __restrict__ a, '
        'const float* __restrict__ gp%s, float* __restrict__ c, int n) {\n'
        '    int i = blockIdx.x * blockDim.x + threadIdx.x;\n'
        '    int n4 = n >> 2;\n'
        '    const float4* __restrict__ a4 = reinterpret_cast<const float4*>(a);\n'
        '    const float4* __restrict__ g4 = reinterpret_cast<const float4*>(gp);\n'
        '    float4* __restrict__ c4 = reinterpret_cast<float4*>(c);\n'
        '    if (i < n4) {\n'
        '        float4 va = a4[i]; float4 vg = g4[i]; float4 r; float x; float g;\n'
        '        x = va.x; g = vg.x; r.x = (%s);\n'
        '        x = va.y; g = vg.y; r.y = (%s);\n'
        '        x = va.z; g = vg.z; r.z = (%s);\n'
        '        x = va.w; g = vg.w; r.w = (%s);\n'
        '        c4[i] = r;\n'
        '    }\n'
        '    if (blockIdx.x == 0 && threadIdx.x < (unsigned)(n & 3)) {\n'
        '        int j = (n4 << 2) + (int)threadIdx.x;\n'
        '        float x = a[j]; float g = gp[j]; c[j] = (%s);\n'
        '    }\n'
        '}\n' % (_PREFIX, name, psig, bwd, bwd, bwd, bwd, bwd))
    return "\n".join(out)


def _generate_ewise_source():
    parts = [
        "/* R233 auto-generated unary kernels (see native_kernels.UNARY_SPECS) */\n",
        _UNARY_HELPERS,
    ]
    for spec in UNARY_SPECS.values():
        parts.append(_gen_unary_source(spec))
    return "".join(parts)


# ═══════════════════════════════════════════════════════════════════════════
# 2. 池化原生内核（固定池化 2D/3D avg/max + adaptive 2D/3D avg/max）
# ═══════════════════════════════════════════════════════════════════════════

_POOL_SOURCE = r"""
/* ── R233 pooling helpers ─────────────────────────────────────────────── */
__device__ __forceinline__ int r233_axis_count(int o, int n, int k, int s, int p, int cip) {
    int i0 = o * s - p;
    int lim_lo = cip ? -p : 0;
    int lim_hi = cip ? (n + p) : n;
    int lo = i0 > lim_lo ? i0 : lim_lo;
    int hi = i0 + k;
    if (hi > lim_hi) hi = lim_hi;
    int c = hi - lo;
    return c < 0 ? 0 : c;
}

__device__ __forceinline__ float r233_avg_divisor(
    int od, int oh, int ow, int D, int H, int W,
    int kd, int kh, int kw, int sd, int sh, int sw,
    int pd, int ph, int pw, int cip, float div_override) {
    if (div_override > 0.0f) return div_override;
    int cd = D > 0 ? r233_axis_count(od, D, kd, sd, pd, cip) : 1;
    int ch = r233_axis_count(oh, H, kh, sh, ph, cip);
    int cw = r233_axis_count(ow, W, kw, sw, pw, cip);
    float cnt = (float)(cd * ch * cw);
    return cnt < 1.0f ? 1.0f : cnt;
}

__device__ __forceinline__ void r233_win_range(int i, int n, int k, int s, int p, int out,
                                               int* lo, int* hi) {
    (void)n;
    int a = i + p - k + 1;
    int l = a > 0 ? (a + s - 1) / s : 0;
    int h = (i + p) / s;
    if (h > out - 1) h = out - 1;
    *lo = l;
    *hi = h;
}

__device__ __forceinline__ void r233_adapt_bounds(int o, int in, int out, int* lo, int* hi) {
    *lo = (o * in) / out;
    *hi = ((o + 1) * in + out - 1) / out;
}

__device__ __forceinline__ void r233_adapt_in_range(int i, int in, int out, int* lo, int* hi) {
    int l = (i * out) / in;
    int h = ((i + 1) * out + in - 1) / in - 1;
    if (h > out - 1) h = out - 1;
    *lo = l;
    *hi = h;
}

/* ── fixed avg_pool2d ── */
extern "C" __global__ void r233_avgpool2d_fwd(
    const float* __restrict__ x, float* __restrict__ y,
    int N, int C, int H, int W, int OH, int OW,
    int kh, int kw, int sh, int sw, int ph, int pw,
    int cip, float div_override) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)N * C * OH * OW;
    if (idx >= total) return;
    int ow = (int)(idx % OW); long long t = idx / OW;
    int oh = (int)(t % OH); t /= OH;
    int c = (int)(t % C); int n = (int)(t / C);
    int ih0 = oh * sh - ph, iw0 = ow * sw - pw;
    int ih_lo = ih0 < 0 ? 0 : ih0;
    int ih_hi = ih0 + kh; if (ih_hi > H) ih_hi = H;
    int iw_lo = iw0 < 0 ? 0 : iw0;
    int iw_hi = iw0 + kw; if (iw_hi > W) iw_hi = W;
    float s = 0.0f;
    const float* xp = x + ((long long)(n * C + c)) * H * W;
    for (int ih = ih_lo; ih < ih_hi; ++ih) {
        const float* row = xp + (long long)ih * W;
        for (int iw = iw_lo; iw < iw_hi; ++iw) s += row[iw];
    }
    float cnt = r233_avg_divisor(0, oh, ow, 0, H, W, 1, kh, kw, 1, sh, sw, 0, ph, pw, cip, div_override);
    y[idx] = s / cnt;
}

extern "C" __global__ void r233_avgpool2d_bwd(
    const float* __restrict__ g, float* __restrict__ dx,
    int N, int C, int H, int W, int OH, int OW,
    int kh, int kw, int sh, int sw, int ph, int pw,
    int cip, float div_override) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)N * C * H * W;
    if (idx >= total) return;
    int iw = (int)(idx % W); long long t = idx / W;
    int ih = (int)(t % H); t /= H;
    int c = (int)(t % C); int n = (int)(t / C);
    int oh_lo, oh_hi, ow_lo, ow_hi;
    r233_win_range(ih, H, kh, sh, ph, OH, &oh_lo, &oh_hi);
    r233_win_range(iw, W, kw, sw, pw, OW, &ow_lo, &ow_hi);
    float acc = 0.0f;
    long long nc = (long long)(n * C + c);
    for (int oh = oh_lo; oh <= oh_hi; ++oh) {
        for (int ow = ow_lo; ow <= ow_hi; ++ow) {
            float cnt = r233_avg_divisor(0, oh, ow, 0, H, W, 1, kh, kw, 1, sh, sw, 0, ph, pw, cip, div_override);
            acc += g[(nc * OH + oh) * OW + ow] / cnt;
        }
    }
    dx[idx] = acc;
}

/* ── fixed max_pool2d ── */
extern "C" __global__ void r233_maxpool2d_fwd(
    const float* __restrict__ x, float* __restrict__ y, int* __restrict__ arg,
    int N, int C, int H, int W, int OH, int OW,
    int kh, int kw, int sh, int sw, int ph, int pw) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)N * C * OH * OW;
    if (idx >= total) return;
    int ow = (int)(idx % OW); long long t = idx / OW;
    int oh = (int)(t % OH); t /= OH;
    int c = (int)(t % C); int n = (int)(t / C);
    int ih0 = oh * sh - ph, iw0 = ow * sw - pw;
    int ih_lo = ih0 < 0 ? 0 : ih0;
    int ih_hi = ih0 + kh; if (ih_hi > H) ih_hi = H;
    int iw_lo = iw0 < 0 ? 0 : iw0;
    int iw_hi = iw0 + kw; if (iw_hi > W) iw_hi = W;
    const float* xp = x + ((long long)(n * C + c)) * H * W;
    float best = __int_as_float(0xff800000u);
    int bi = 0;
    for (int ih = ih_lo; ih < ih_hi; ++ih) {
        const float* row = xp + (long long)ih * W;
        for (int iw = iw_lo; iw < iw_hi; ++iw) {
            float v = row[iw];
            if (v > best) { best = v; bi = ih * W + iw; }
        }
    }
    y[idx] = best;
    arg[idx] = bi;
}

extern "C" __global__ void r233_maxpool2d_bwd(
    const float* __restrict__ g, const int* __restrict__ arg, float* __restrict__ dx,
    int N, int C, int H, int W, int OH, int OW,
    int kh, int kw, int sh, int sw, int ph, int pw) {
    (void)N; (void)C;
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)N * C * H * W;
    if (idx >= total) return;
    int iw = (int)(idx % W); long long t = idx / W;
    int ih = (int)(t % H); t /= H;
    int c = (int)(t % C); int n = (int)(t / C);
    int local = ih * W + iw;
    int oh_lo, oh_hi, ow_lo, ow_hi;
    r233_win_range(ih, H, kh, sh, ph, OH, &oh_lo, &oh_hi);
    r233_win_range(iw, W, kw, sw, pw, OW, &ow_lo, &ow_hi);
    float acc = 0.0f;
    long long nc = (long long)(n * C + c);
    for (int oh = oh_lo; oh <= oh_hi; ++oh) {
        for (int ow = ow_lo; ow <= ow_hi; ++ow) {
            long long o = (nc * OH + oh) * OW + ow;
            if (arg[o] == local) acc += g[o];
        }
    }
    dx[idx] = acc;
}

/* ── fixed avg_pool3d ── */
extern "C" __global__ void r233_avgpool3d_fwd(
    const float* __restrict__ x, float* __restrict__ y,
    int N, int C, int D, int H, int W, int OD, int OH, int OW,
    int kd, int kh, int kw, int sd, int sh, int sw,
    int pd, int ph, int pw, int cip, float div_override) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)N * C * OD * OH * OW;
    if (idx >= total) return;
    int ow = (int)(idx % OW); long long t = idx / OW;
    int oh = (int)(t % OH); t /= OH;
    int od = (int)(t % OD); t /= OD;
    int c = (int)(t % C); int n = (int)(t / C);
    int id0 = od * sd - pd, ih0 = oh * sh - ph, iw0 = ow * sw - pw;
    int id_lo = id0 < 0 ? 0 : id0;
    int id_hi = id0 + kd; if (id_hi > D) id_hi = D;
    int ih_lo = ih0 < 0 ? 0 : ih0;
    int ih_hi = ih0 + kh; if (ih_hi > H) ih_hi = H;
    int iw_lo = iw0 < 0 ? 0 : iw0;
    int iw_hi = iw0 + kw; if (iw_hi > W) iw_hi = W;
    const float* xp = x + ((long long)(n * C + c)) * D * H * W;
    float s = 0.0f;
    for (int id = id_lo; id < id_hi; ++id) {
        const float* dp = xp + (long long)id * H * W;
        for (int ih = ih_lo; ih < ih_hi; ++ih) {
            const float* row = dp + (long long)ih * W;
            for (int iw = iw_lo; iw < iw_hi; ++iw) s += row[iw];
        }
    }
    float cnt = r233_avg_divisor(od, oh, ow, D, H, W, kd, kh, kw, sd, sh, sw, pd, ph, pw, cip, div_override);
    y[idx] = s / cnt;
}

extern "C" __global__ void r233_avgpool3d_bwd(
    const float* __restrict__ g, float* __restrict__ dx,
    int N, int C, int D, int H, int W, int OD, int OH, int OW,
    int kd, int kh, int kw, int sd, int sh, int sw,
    int pd, int ph, int pw, int cip, float div_override) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)N * C * D * H * W;
    if (idx >= total) return;
    int iw = (int)(idx % W); long long t = idx / W;
    int ih = (int)(t % H); t /= H;
    int id = (int)(t % D); t /= D;
    int c = (int)(t % C); int n = (int)(t / C);
    int od_lo, od_hi, oh_lo, oh_hi, ow_lo, ow_hi;
    r233_win_range(id, D, kd, sd, pd, OD, &od_lo, &od_hi);
    r233_win_range(ih, H, kh, sh, ph, OH, &oh_lo, &oh_hi);
    r233_win_range(iw, W, kw, sw, pw, OW, &ow_lo, &ow_hi);
    float acc = 0.0f;
    long long nc = (long long)(n * C + c);
    for (int od = od_lo; od <= od_hi; ++od) {
        for (int oh = oh_lo; oh <= oh_hi; ++oh) {
            for (int ow = ow_lo; ow <= ow_hi; ++ow) {
                float cnt = r233_avg_divisor(od, oh, ow, D, H, W, kd, kh, kw, sd, sh, sw, pd, ph, pw, cip, div_override);
                acc += g[((nc * OD + od) * OH + oh) * OW + ow] / cnt;
            }
        }
    }
    dx[idx] = acc;
}

/* ── fixed max_pool3d ── */
extern "C" __global__ void r233_maxpool3d_fwd(
    const float* __restrict__ x, float* __restrict__ y, int* __restrict__ arg,
    int N, int C, int D, int H, int W, int OD, int OH, int OW,
    int kd, int kh, int kw, int sd, int sh, int sw,
    int pd, int ph, int pw) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)N * C * OD * OH * OW;
    if (idx >= total) return;
    int ow = (int)(idx % OW); long long t = idx / OW;
    int oh = (int)(t % OH); t /= OH;
    int od = (int)(t % OD); t /= OD;
    int c = (int)(t % C); int n = (int)(t / C);
    int id0 = od * sd - pd, ih0 = oh * sh - ph, iw0 = ow * sw - pw;
    int id_lo = id0 < 0 ? 0 : id0;
    int id_hi = id0 + kd; if (id_hi > D) id_hi = D;
    int ih_lo = ih0 < 0 ? 0 : ih0;
    int ih_hi = ih0 + kh; if (ih_hi > H) ih_hi = H;
    int iw_lo = iw0 < 0 ? 0 : iw0;
    int iw_hi = iw0 + kw; if (iw_hi > W) iw_hi = W;
    const float* xp = x + ((long long)(n * C + c)) * D * H * W;
    float best = __int_as_float(0xff800000u);
    int bi = 0;
    for (int id = id_lo; id < id_hi; ++id) {
        const float* dp = xp + (long long)id * H * W;
        for (int ih = ih_lo; ih < ih_hi; ++ih) {
            const float* row = dp + (long long)ih * W;
            for (int iw = iw_lo; iw < iw_hi; ++iw) {
                float v = row[iw];
                if (v > best) { best = v; bi = (id * H + ih) * W + iw; }
            }
        }
    }
    y[idx] = best;
    arg[idx] = bi;
}

extern "C" __global__ void r233_maxpool3d_bwd(
    const float* __restrict__ g, const int* __restrict__ arg, float* __restrict__ dx,
    int N, int C, int D, int H, int W, int OD, int OH, int OW,
    int kd, int kh, int kw, int sd, int sh, int sw,
    int pd, int ph, int pw) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)N * C * D * H * W;
    if (idx >= total) return;
    int iw = (int)(idx % W); long long t = idx / W;
    int ih = (int)(t % H); t /= H;
    int id = (int)(t % D); t /= D;
    int c = (int)(t % C); int n = (int)(t / C);
    int local = (id * H + ih) * W + iw;
    int od_lo, od_hi, oh_lo, oh_hi, ow_lo, ow_hi;
    r233_win_range(id, D, kd, sd, pd, OD, &od_lo, &od_hi);
    r233_win_range(ih, H, kh, sh, ph, OH, &oh_lo, &oh_hi);
    r233_win_range(iw, W, kw, sw, pw, OW, &ow_lo, &ow_hi);
    float acc = 0.0f;
    long long nc = (long long)(n * C + c);
    for (int od = od_lo; od <= od_hi; ++od) {
        for (int oh = oh_lo; oh <= oh_hi; ++oh) {
            for (int ow = ow_lo; ow <= ow_hi; ++ow) {
                long long o = ((nc * OD + od) * OH + oh) * OW + ow;
                if (arg[o] == local) acc += g[o];
            }
        }
    }
    dx[idx] = acc;
}

/* ── adaptive avg_pool2d ── */
extern "C" __global__ void r233_adaptavg2d_fwd(
    const float* __restrict__ x, float* __restrict__ y,
    int N, int C, int H, int W, int OH, int OW) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)N * C * OH * OW;
    if (idx >= total) return;
    int ow = (int)(idx % OW); long long t = idx / OW;
    int oh = (int)(t % OH); t /= OH;
    int c = (int)(t % C); int n = (int)(t / C);
    int ih0, ih1, iw0, iw1;
    r233_adapt_bounds(oh, H, OH, &ih0, &ih1);
    r233_adapt_bounds(ow, W, OW, &iw0, &iw1);
    const float* xp = x + ((long long)(n * C + c)) * H * W;
    float s = 0.0f;
    for (int ih = ih0; ih < ih1; ++ih) {
        const float* row = xp + (long long)ih * W;
        for (int iw = iw0; iw < iw1; ++iw) s += row[iw];
    }
    y[idx] = s / (float)((ih1 - ih0) * (iw1 - iw0));
}

extern "C" __global__ void r233_adaptavg2d_bwd(
    const float* __restrict__ g, float* __restrict__ dx,
    int N, int C, int H, int W, int OH, int OW) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)N * C * H * W;
    if (idx >= total) return;
    int iw = (int)(idx % W); long long t = idx / W;
    int ih = (int)(t % H); t /= H;
    int c = (int)(t % C); int n = (int)(t / C);
    int oh_lo, oh_hi, ow_lo, ow_hi;
    r233_adapt_in_range(ih, H, OH, &oh_lo, &oh_hi);
    r233_adapt_in_range(iw, W, OW, &ow_lo, &ow_hi);
    long long nc = (long long)(n * C + c);
    float acc = 0.0f;
    for (int oh = oh_lo; oh <= oh_hi; ++oh) {
        int ih0, ih1;
        r233_adapt_bounds(oh, H, OH, &ih0, &ih1);
        for (int ow = ow_lo; ow <= ow_hi; ++ow) {
            int iw0, iw1;
            r233_adapt_bounds(ow, W, OW, &iw0, &iw1);
            float cnt = (float)((ih1 - ih0) * (iw1 - iw0));
            acc += g[(nc * OH + oh) * OW + ow] / cnt;
        }
    }
    dx[idx] = acc;
}

/* ── adaptive max_pool2d ── */
extern "C" __global__ void r233_adaptmax2d_fwd(
    const float* __restrict__ x, float* __restrict__ y, int* __restrict__ arg,
    int N, int C, int H, int W, int OH, int OW) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)N * C * OH * OW;
    if (idx >= total) return;
    int ow = (int)(idx % OW); long long t = idx / OW;
    int oh = (int)(t % OH); t /= OH;
    int c = (int)(t % C); int n = (int)(t / C);
    int ih0, ih1, iw0, iw1;
    r233_adapt_bounds(oh, H, OH, &ih0, &ih1);
    r233_adapt_bounds(ow, W, OW, &iw0, &iw1);
    const float* xp = x + ((long long)(n * C + c)) * H * W;
    float best = __int_as_float(0xff800000u);
    int bi = 0;
    for (int ih = ih0; ih < ih1; ++ih) {
        const float* row = xp + (long long)ih * W;
        for (int iw = iw0; iw < iw1; ++iw) {
            float v = row[iw];
            if (v > best) { best = v; bi = ih * W + iw; }
        }
    }
    y[idx] = best;
    arg[idx] = bi;
}

extern "C" __global__ void r233_adaptmax2d_bwd(
    const float* __restrict__ g, const int* __restrict__ arg, float* __restrict__ dx,
    int N, int C, int H, int W, int OH, int OW) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)N * C * H * W;
    if (idx >= total) return;
    int iw = (int)(idx % W); long long t = idx / W;
    int ih = (int)(t % H); t /= H;
    int c = (int)(t % C); int n = (int)(t / C);
    int local = ih * W + iw;
    int oh_lo, oh_hi, ow_lo, ow_hi;
    r233_adapt_in_range(ih, H, OH, &oh_lo, &oh_hi);
    r233_adapt_in_range(iw, W, OW, &ow_lo, &ow_hi);
    long long nc = (long long)(n * C + c);
    float acc = 0.0f;
    for (int oh = oh_lo; oh <= oh_hi; ++oh) {
        for (int ow = ow_lo; ow <= ow_hi; ++ow) {
            long long o = (nc * OH + oh) * OW + ow;
            if (arg[o] == local) acc += g[o];
        }
    }
    dx[idx] = acc;
}

/* ── adaptive avg_pool3d ── */
extern "C" __global__ void r233_adaptavg3d_fwd(
    const float* __restrict__ x, float* __restrict__ y,
    int N, int C, int D, int H, int W, int OD, int OH, int OW) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)N * C * OD * OH * OW;
    if (idx >= total) return;
    int ow = (int)(idx % OW); long long t = idx / OW;
    int oh = (int)(t % OH); t /= OH;
    int od = (int)(t % OD); t /= OD;
    int c = (int)(t % C); int n = (int)(t / C);
    int id0, id1, ih0, ih1, iw0, iw1;
    r233_adapt_bounds(od, D, OD, &id0, &id1);
    r233_adapt_bounds(oh, H, OH, &ih0, &ih1);
    r233_adapt_bounds(ow, W, OW, &iw0, &iw1);
    const float* xp = x + ((long long)(n * C + c)) * D * H * W;
    float s = 0.0f;
    for (int id = id0; id < id1; ++id) {
        const float* dp = xp + (long long)id * H * W;
        for (int ih = ih0; ih < ih1; ++ih) {
            const float* row = dp + (long long)ih * W;
            for (int iw = iw0; iw < iw1; ++iw) s += row[iw];
        }
    }
    y[idx] = s / (float)((id1 - id0) * (ih1 - ih0) * (iw1 - iw0));
}

extern "C" __global__ void r233_adaptavg3d_bwd(
    const float* __restrict__ g, float* __restrict__ dx,
    int N, int C, int D, int H, int W, int OD, int OH, int OW) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)N * C * D * H * W;
    if (idx >= total) return;
    int iw = (int)(idx % W); long long t = idx / W;
    int ih = (int)(t % H); t /= H;
    int id = (int)(t % D); t /= D;
    int c = (int)(t % C); int n = (int)(t / C);
    int od_lo, od_hi, oh_lo, oh_hi, ow_lo, ow_hi;
    r233_adapt_in_range(id, D, OD, &od_lo, &od_hi);
    r233_adapt_in_range(ih, H, OH, &oh_lo, &oh_hi);
    r233_adapt_in_range(iw, W, OW, &ow_lo, &ow_hi);
    long long nc = (long long)(n * C + c);
    float acc = 0.0f;
    for (int od = od_lo; od <= od_hi; ++od) {
        int id0, id1;
        r233_adapt_bounds(od, D, OD, &id0, &id1);
        for (int oh = oh_lo; oh <= oh_hi; ++oh) {
            int ih0, ih1;
            r233_adapt_bounds(oh, H, OH, &ih0, &ih1);
            for (int ow = ow_lo; ow <= ow_hi; ++ow) {
                int iw0, iw1;
                r233_adapt_bounds(ow, W, OW, &iw0, &iw1);
                float cnt = (float)((id1 - id0) * (ih1 - ih0) * (iw1 - iw0));
                acc += g[((nc * OD + od) * OH + oh) * OW + ow] / cnt;
            }
        }
    }
    dx[idx] = acc;
}

/* ── adaptive max_pool3d ── */
extern "C" __global__ void r233_adaptmax3d_fwd(
    const float* __restrict__ x, float* __restrict__ y, int* __restrict__ arg,
    int N, int C, int D, int H, int W, int OD, int OH, int OW) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)N * C * OD * OH * OW;
    if (idx >= total) return;
    int ow = (int)(idx % OW); long long t = idx / OW;
    int oh = (int)(t % OH); t /= OH;
    int od = (int)(t % OD); t /= OD;
    int c = (int)(t % C); int n = (int)(t / C);
    int id0, id1, ih0, ih1, iw0, iw1;
    r233_adapt_bounds(od, D, OD, &id0, &id1);
    r233_adapt_bounds(oh, H, OH, &ih0, &ih1);
    r233_adapt_bounds(ow, W, OW, &iw0, &iw1);
    const float* xp = x + ((long long)(n * C + c)) * D * H * W;
    float best = __int_as_float(0xff800000u);
    int bi = 0;
    for (int id = id0; id < id1; ++id) {
        const float* dp = xp + (long long)id * H * W;
        for (int ih = ih0; ih < ih1; ++ih) {
            const float* row = dp + (long long)ih * W;
            for (int iw = iw0; iw < iw1; ++iw) {
                float v = row[iw];
                if (v > best) { best = v; bi = (id * H + ih) * W + iw; }
            }
        }
    }
    y[idx] = best;
    arg[idx] = bi;
}

extern "C" __global__ void r233_adaptmax3d_bwd(
    const float* __restrict__ g, const int* __restrict__ arg, float* __restrict__ dx,
    int N, int C, int D, int H, int W, int OD, int OH, int OW) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)N * C * D * H * W;
    if (idx >= total) return;
    int iw = (int)(idx % W); long long t = idx / W;
    int ih = (int)(t % H); t /= H;
    int id = (int)(t % D); t /= D;
    int c = (int)(t % C); int n = (int)(t / C);
    int local = (id * H + ih) * W + iw;
    int od_lo, od_hi, oh_lo, oh_hi, ow_lo, ow_hi;
    r233_adapt_in_range(id, D, OD, &od_lo, &od_hi);
    r233_adapt_in_range(ih, H, OH, &oh_lo, &oh_hi);
    r233_adapt_in_range(iw, W, OW, &ow_lo, &ow_hi);
    long long nc = (long long)(n * C + c);
    float acc = 0.0f;
    for (int od = od_lo; od <= od_hi; ++od) {
        for (int oh = oh_lo; oh <= oh_hi; ++oh) {
            for (int ow = ow_lo; ow <= ow_hi; ++ow) {
                long long o = ((nc * OD + od) * OH + oh) * OW + ow;
                if (arg[o] == local) acc += g[o];
            }
        }
    }
    dx[idx] = acc;
}

/* ── R237: dedicated 1D pooling（avg/max；x/y 视为 [NC, L] / [NC, OL]） ── */
__device__ __forceinline__ float r233_avg1d_div(int ol, int L, int k, int s, int p,
                                                int cip, float div_override) {
    if (div_override > 0.0f) return div_override;
    int i0 = ol * s - p;
    int lim_lo = cip ? -p : 0;
    int lim_hi = cip ? (L + p) : L;
    int lo = i0 > lim_lo ? i0 : lim_lo;
    int hi = i0 + k;
    if (hi > lim_hi) hi = lim_hi;
    int c = hi - lo;
    float cnt = (float)(c < 0 ? 0 : c);
    return cnt < 1.0f ? 1.0f : cnt;
}

extern "C" __global__ void r233_avgpool1d_fwd(
    const float* __restrict__ x, float* __restrict__ y,
    int NC, int L, int OL, int k, int s, int p, int cip, float div_override) {
    long long total = (long long)NC * OL;
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int ol = (int)(idx % OL);
    int nc = (int)(idx / OL);
    int i0 = ol * s - p;
    int lo = i0 < 0 ? 0 : i0;
    int hi = i0 + k;
    if (hi > L) hi = L;
    const float* row = x + (long long)nc * L;
    float acc = 0.0f;
    for (int i = lo; i < hi; ++i) acc += row[i];
    y[idx] = acc / r233_avg1d_div(ol, L, k, s, p, cip, div_override);
}

extern "C" __global__ void r233_avgpool1d_bwd(
    const float* __restrict__ g, float* __restrict__ dx,
    int NC, int L, int OL, int k, int s, int p, int cip, float div_override) {
    long long total = (long long)NC * L;
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int i = (int)(idx % L);
    int nc = (int)(idx / L);
    int lo, hi;
    r233_win_range(i, L, k, s, p, OL, &lo, &hi);
    const float* gr = g + (long long)nc * OL;
    float acc = 0.0f;
    for (int ol = lo; ol <= hi; ++ol) {
        acc += gr[ol] / r233_avg1d_div(ol, L, k, s, p, cip, div_override);
    }
    dx[idx] = acc;
}

extern "C" __global__ void r233_maxpool1d_fwd(
    const float* __restrict__ x, float* __restrict__ y, int* __restrict__ arg,
    int NC, int L, int OL, int k, int s, int p) {
    long long total = (long long)NC * OL;
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int ol = (int)(idx % OL);
    int nc = (int)(idx / OL);
    int i0 = ol * s - p;
    int lo = i0 < 0 ? 0 : i0;
    int hi = i0 + k;
    if (hi > L) hi = L;
    const float* row = x + (long long)nc * L;
    float best = __int_as_float(0xff800000u);
    int bi = 0;
    for (int i = lo; i < hi; ++i) {
        float v = row[i];
        if (v > best) { best = v; bi = i; }
    }
    y[idx] = best;
    arg[idx] = bi;
}

extern "C" __global__ void r233_maxpool1d_bwd(
    const float* __restrict__ g, const int* __restrict__ arg, float* __restrict__ dx,
    int NC, int L, int OL, int k, int s, int p) {
    long long total = (long long)NC * L;
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int i = (int)(idx % L);
    int nc = (int)(idx / L);
    int lo, hi;
    r233_win_range(i, L, k, s, p, OL, &lo, &hi);
    const float* gr = g + (long long)nc * OL;
    const int* ar = arg + (long long)nc * OL;
    float acc = 0.0f;
    for (int ol = lo; ol <= hi; ++ol) {
        if (ar[ol] == i) acc += gr[ol];
    }
    dx[idx] = acc;
}
"""

# ═══════════════════════════════════════════════════════════════════════════
# 3. 极值归约原生内核（rowwise_min 与 rowwise_max 对称 + 任意轴 axis extreme）
# ═══════════════════════════════════════════════════════════════════════════

_REDUCE_SOURCE = r"""
/* ── rowwise min / argmin（与主模块 rowwise_max 对称：并列取第一个） ── */
extern "C" __global__ void r233_rowwise_min(const float* __restrict__ x, float* out, float* idx,
                                            int rows, int k) {
    __shared__ float sv[32];
    __shared__ int si[32];
    int r = (int)blockIdx.x;
    if (r >= rows || k <= 0) return;
    const float* row = x + (long long)r * k;
    const int tid = (int)threadIdx.x;
    const int nt = (int)blockDim.x;
    const int nw = (nt + 31) >> 5;
    float bv = __int_as_float(0x7f800000u);
    int bi = 0;
    for (int j = tid; j < k; j += nt) {
        float v = row[j];
        if (v < bv) { bv = v; bi = j; }
    }
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xffffffffu, bv, off);
        int oi = __shfl_down_sync(0xffffffffu, bi, off);
        if (ov < bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if ((tid & 31) == 0) { sv[tid >> 5] = bv; si[tid >> 5] = bi; }
    __syncthreads();
    if (tid < 32) {
        float v = (tid < nw) ? sv[tid] : __int_as_float(0x7f800000u);
        int j = (tid < nw) ? si[tid] : 0;
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xffffffffu, v, off);
            int oi = __shfl_down_sync(0xffffffffu, j, off);
            if (ov < v || (ov == v && oi < j)) { v = ov; j = oi; }
        }
        if (tid == 0) { out[r] = v; idx[r] = (float)j; }
    }
}

extern "C" __global__ void r233_rowwise_min_bwd(const float* __restrict__ g, const float* __restrict__ idx,
                                                float* dx, int rows, int k) {
    int r = (int)blockIdx.x;
    if (r >= rows || k <= 0) return;
    float* row = dx + (long long)r * k;
    const int tid = (int)threadIdx.x;
    const int nt = (int)blockDim.x;
    for (int j = tid; j < k; j += nt) row[j] = 0.f;
    __syncthreads();
    if (tid == 0) row[(int)idx[r]] = g[r];
}

/* ── 任意轴 extreme 归约：x 视为 [outer, R, inner]，输出 [outer, inner] ── */
extern "C" __global__ void r233_axis_extreme_fwd(
    const float* __restrict__ x, float* __restrict__ out, int* __restrict__ idx,
    int outer, int R, int inner, int is_max) {
    long long oi = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)outer * inner;
    if (oi >= total) return;
    int i = (int)(oi % inner); int o = (int)(oi / inner);
    const float* base = x + ((long long)o * R) * inner + i;
    float best = is_max ? __int_as_float(0xff800000u) : __int_as_float(0x7f800000u);
    int bi = 0;
    for (int r = 0; r < R; ++r) {
        float v = base[(long long)r * inner];
        if (is_max ? (v > best) : (v < best)) { best = v; bi = r; }
    }
    out[oi] = best;
    idx[oi] = bi;
}

extern "C" __global__ void r233_axis_extreme_bwd(
    const float* __restrict__ g, const int* __restrict__ idx, float* __restrict__ dx,
    int outer, int R, int inner) {
    long long ii = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)outer * R * inner;
    if (ii >= total) return;
    int i = (int)(ii % inner); long long t = ii / inner;
    int r = (int)(t % R); int o = (int)(t / R);
    long long oi = (long long)o * inner + i;
    dx[ii] = (idx[oi] == r) ? g[oi] : 0.0f;
}

/* ── R237: dim=None 两段式极致归约（block 局部 → 最终归约；并列取最小全局下标） ── */
extern "C" __global__ void r233_global_extreme_part(
    const float* __restrict__ x, float* __restrict__ pval,
    int* __restrict__ pidx, int n, int nblocks, int is_max) {
    __shared__ float sv[32];
    __shared__ int si[32];
    int b = (int)blockIdx.x;
    int tid = (int)threadIdx.x;
    int nt = (int)blockDim.x;
    int chunk = (n + nblocks - 1) / nblocks;
    int lo = b * chunk;
    int hi = lo + chunk;
    if (hi > n) hi = n;
    float bv = is_max ? __int_as_float(0xff800000u) : __int_as_float(0x7f800000u);
    int bi = 0x7fffffff;
    for (int i = lo + tid; i < hi; i += nt) {
        float v = x[i];
        bool better = is_max ? (v > bv || (v == bv && i < bi))
                             : (v < bv || (v == bv && i < bi));
        if (better) { bv = v; bi = i; }
    }
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xffffffffu, bv, off);
        int oi = __shfl_down_sync(0xffffffffu, bi, off);
        bool better = is_max ? (ov > bv || (ov == bv && oi < bi))
                             : (ov < bv || (ov == bv && oi < bi));
        if (better) { bv = ov; bi = oi; }
    }
    int lane = tid & 31;
    int wid = tid >> 5;
    int nw = (nt + 31) >> 5;
    if (lane == 0) { sv[wid] = bv; si[wid] = bi; }
    __syncthreads();
    if (tid == 0) {
        float fv = sv[0]; int fi = si[0];
        for (int w = 1; w < nw; ++w) {
            float ov = sv[w]; int oi = si[w];
            bool better = is_max ? (ov > fv || (ov == fv && oi < fi))
                                 : (ov < fv || (ov == fv && oi < fi));
            if (better) { fv = ov; fi = oi; }
        }
        pval[b] = fv;
        pidx[b] = fi;
    }
}

extern "C" __global__ void r233_global_extreme_final(
    const float* __restrict__ pval, const int* __restrict__ pidx,
    float* __restrict__ out, int* __restrict__ oidx, int nblocks, int is_max) {
    __shared__ float sv[8];
    __shared__ int si[8];
    int tid = (int)threadIdx.x;
    int nt = (int)blockDim.x;
    float bv = is_max ? __int_as_float(0xff800000u) : __int_as_float(0x7f800000u);
    int bi = 0x7fffffff;
    for (int i = tid; i < nblocks; i += nt) {
        float v = pval[i];
        int j = pidx[i];
        bool better = is_max ? (v > bv || (v == bv && j < bi))
                             : (v < bv || (v == bv && j < bi));
        if (better) { bv = v; bi = j; }
    }
    int lane = tid & 31;
    int wid = tid >> 5;
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xffffffffu, bv, off);
        int oi = __shfl_down_sync(0xffffffffu, bi, off);
        bool better = is_max ? (ov > bv || (ov == bv && oi < bi))
                             : (ov < bv || (ov == bv && oi < bi));
        if (better) { bv = ov; bi = oi; }
    }
    if (lane == 0) { sv[wid] = bv; si[wid] = bi; }
    __syncthreads();
    if (tid == 0) {
        float fv = sv[0]; int fi = si[0];
        int nw = nt >> 5;
        for (int w = 1; w < nw; ++w) {
            float ov = sv[w]; int oi = si[w];
            bool better = is_max ? (ov > fv || (ov == fv && oi < fi))
                                 : (ov < fv || (ov == fv && oi < fi));
            if (better) { fv = ov; fi = oi; }
        }
        out[0] = fv;
        oidx[0] = fi;
    }
}

extern "C" __global__ void r233_global_extreme_bwd(
    const float* __restrict__ g, const int* __restrict__ idx,
    float* __restrict__ dx, int n) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    dx[i] = (idx[0] == (int)i) ? g[0] : 0.0f;
}
"""

# ═══════════════════════════════════════════════════════════════════════════
# 4. 模块加载/发射抽象
# ═══════════════════════════════════════════════════════════════════════════

_CONV_SOURCE = r"""
/* ── R233/R234: native conv2d im2col / col2im (groups=1; groups>1 由上层按组切片) ──
 * cols 布局: [P=N*OH*OW, K=C*kh*kw]；列序 (c, ka, kb) 与 w.reshape(Cout, C*kh*kw) 一致。
 * 无效(padding)位置写 0；反向 col2im 用输入中心遍历（确定性累加，无 atomic，不需要清零）。
 */
extern "C" __global__ void r233_im2col2d_fwd(
    const float* __restrict__ x, float* __restrict__ cols,
    int N, int C, int H, int W, int OH, int OW,
    int kh, int kw, int sh, int sw, int ph, int pw, int dh, int dw) {
    int K = C * kh * kw;
    long long total = (long long)N * OH * OW * K;
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int j = (int)(idx % K);
    long long p = idx / K;
    int kb = j % kw; int t = j / kw;
    int ka = t % kh; int c = t / kh;
    int ow = (int)(p % OW); p /= OW;
    int oh = (int)(p % OH); int n = (int)(p / OH);
    int ih = oh * sh - ph + ka * dh;
    int iw = ow * sw - pw + kb * dw;
    float v = 0.0f;
    if (ih >= 0 && ih < H && iw >= 0 && iw < W)
        v = x[(((long long)n * C + c) * H + ih) * W + iw];
    cols[idx] = v;
}

extern "C" __global__ void r233_col2im2d_bwd(
    const float* __restrict__ dcols, float* __restrict__ dx,
    int N, int C, int H, int W, int OH, int OW,
    int kh, int kw, int sh, int sw, int ph, int pw, int dh, int dw) {
    long long total = (long long)N * C * H * W;
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int iw = (int)(idx % W); long long t = idx / W;
    int ih = (int)(t % H); t /= H;
    int c = (int)(t % C); int n = (int)(t / C);
    int K = C * kh * kw;
    int col_base = c * kh * kw;
    int a = ih + ph - (kh - 1) * dh;
    int oh_lo = a > 0 ? (a + sh - 1) / sh : 0;
    int oh_hi = (ih + ph) / sh;
    if (oh_hi > OH - 1) oh_hi = OH - 1;
    int b = iw + pw - (kw - 1) * dw;
    int ow_lo = b > 0 ? (b + sw - 1) / sw : 0;
    int ow_hi = (iw + pw) / sw;
    if (ow_hi > OW - 1) ow_hi = OW - 1;
    float acc = 0.0f;
    long long row_base = (long long)n * OH * OW;
    for (int oh = oh_lo; oh <= oh_hi; ++oh) {
        int num_h = ih + ph - oh * sh;
        if (num_h < 0 || (num_h % dh) != 0) continue;
        int ka = num_h / dh;
        if (ka < 0 || ka >= kh) continue;
        for (int ow = ow_lo; ow <= ow_hi; ++ow) {
            int num_w = iw + pw - ow * sw;
            if (num_w < 0 || (num_w % dw) != 0) continue;
            int kb = num_w / dw;
            if (kb < 0 || kb >= kw) continue;
            long long p = row_base + (long long)oh * OW + ow;
            acc += dcols[p * K + col_base + ka * kw + kb];
        }
    }
    dx[idx] = acc;
}

/* ── R237: native conv_transpose1d（fwd / dx / dw / db）──
 * x [N,Cin,L]；w [Cin,Cout_g,K]；y [N,Cout,Lout]；Lout=(L-1)*s-2p+d*(K-1)+op+1；
 * 映射：y[n,co,t] = bias[co] + Σ_{ci∈group(co)} Σ_{k: t=i*s-p+k*d, 0<=i<L} x[n,ci,i]*w[ci,co_g,k]。
 * 反向全部确定性累加、无 atomic：
 *   dx：输入中心（每 (n,ci,i) 枚举 k 与组内 co_g）；dw：每 (ci,co_g,k) 线程遍历 (n,i)；
 *   db：每 co 线程遍历 (n,t)。
 */
extern "C" __global__ void r233_ct1d_fwd(
    const float* __restrict__ x, const float* __restrict__ w,
    const float* __restrict__ bias, float* __restrict__ y,
    int N, int Cin_g, int groups, int L, int Cout_g, int K, int Lout,
    int s, int p, int d, int has_bias) {
    int Cin = Cin_g * groups;
    int Cout = Cout_g * groups;
    long long total = (long long)N * Cout * Lout;
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int t = (int)(idx % Lout);
    long long q = idx / Lout;
    int co = (int)(q % Cout);
    int n = (int)(q / Cout);
    int gi = co / Cout_g;
    int co_g = co - gi * Cout_g;
    int ci_base = gi * Cin_g;
    const float* xn = x + (long long)n * Cin * L;
    float acc = 0.0f;
    for (int k = 0; k < K; ++k) {
        int numer = t + p - k * d;
        if (numer < 0 || (numer % s) != 0) continue;
        int i = numer / s;
        if (i >= L) continue;
        for (int cj = 0; cj < Cin_g; ++cj) {
            int ci = ci_base + cj;
            acc += xn[(long long)ci * L + i] * w[((long long)ci * Cout_g + co_g) * K + k];
        }
    }
    if (has_bias) acc += bias[co];
    y[idx] = acc;
}

extern "C" __global__ void r233_ct1d_dx(
    const float* __restrict__ g, const float* __restrict__ w, float* __restrict__ dx,
    int N, int Cin_g, int groups, int L, int Cout_g, int K, int Lout,
    int s, int p, int d) {
    int Cin = Cin_g * groups;
    int Cout = Cout_g * groups;
    long long total = (long long)N * Cin * L;
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int i = (int)(idx % L);
    long long q = idx / L;
    int ci = (int)(q % Cin);
    int n = (int)(q / Cin);
    int gi = ci / Cin_g;
    int co_base = gi * Cout_g;
    const float* gn = g + (long long)n * Cout * Lout;
    float acc = 0.0f;
    for (int k = 0; k < K; ++k) {
        int t = i * s - p + k * d;
        if (t < 0 || t >= Lout) continue;
        for (int cg = 0; cg < Cout_g; ++cg) {
            int co = co_base + cg;
            acc += gn[(long long)co * Lout + t] * w[((long long)ci * Cout_g + cg) * K + k];
        }
    }
    dx[idx] = acc;
}

extern "C" __global__ void r233_ct1d_dw(
    const float* __restrict__ x, const float* __restrict__ g, float* __restrict__ dw,
    int N, int Cin_g, int groups, int L, int Cout_g, int K, int Lout,
    int s, int p, int d) {
    int Cin = Cin_g * groups;
    int Cout = Cout_g * groups;
    long long total = (long long)Cin * Cout_g * K;
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int k = (int)(idx % K);
    long long q = idx / K;
    int cg = (int)(q % Cout_g);
    int ci = (int)(q / Cout_g);
    int gi = ci / Cin_g;
    int co = gi * Cout_g + cg;
    float acc = 0.0f;
    for (int n = 0; n < N; ++n) {
        const float* xn = x + ((long long)n * Cin + ci) * L;
        const float* gn = g + ((long long)n * Cout + co) * Lout;
        for (int i = 0; i < L; ++i) {
            int t = i * s - p + k * d;
            if (t >= 0 && t < Lout) acc += xn[i] * gn[t];
        }
    }
    dw[idx] = acc;
}

extern "C" __global__ void r233_ct1d_db(
    const float* __restrict__ g, float* __restrict__ db,
    int N, int Cout, int Lout) {
    int co = (int)blockIdx.x * blockDim.x + threadIdx.x;
    if (co >= Cout) return;
    float acc = 0.0f;
    for (int n = 0; n < N; ++n) {
        const float* gn = g + ((long long)n * Cout + co) * Lout;
        for (int t = 0; t < Lout; ++t) acc += gn[t];
    }
    db[co] = acc;
}
"""

_NORM_SOURCE = r"""
/* ── R234: native instance_norm（per-(N,C) 两遍均值/方差 + 仿射，fwd/bwd，任意空间维展平） ──
 * 布局：x/y/g/dx 连续 [rows=N*C, S=prod(spatial)]；weight/bias [C]。
 * 前向两遍（先均值、再中心化方差，数值稳定）；反向按标准 BN 公式：
 *   dx_i = (γ/σ) * (g_i - mean(g) - xhat_i * mean(g*xhat))
 * 并输出每行 sum(g*xhat) / sum(g) 供按通道累加得到 dγ / dβ。
 */
__device__ __forceinline__ float r233_warp_sum2(float v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    return v;
}

extern "C" __global__ void r233_instancenorm_fwd(
    const float* __restrict__ x, float* __restrict__ y,
    float* __restrict__ mean, float* __restrict__ rstd,
    const float* __restrict__ w, const float* __restrict__ b,
    int rows, int S, int C, float eps, int has_affine) {
    __shared__ float sh[32];
    int r = (int)blockIdx.x;
    if (r >= rows || S <= 0) return;
    const float* xr = x + (long long)r * S;
    float* yr = y + (long long)r * S;
    int tid = (int)threadIdx.x;
    int nt = (int)blockDim.x;
    int nw = (nt + 31) >> 5;
    int lane = tid & 31, wid = tid >> 5;
    /* pass 1: mean */
    float s = 0.0f;
    for (int i = tid; i < S; i += nt) s += xr[i];
    s = r233_warp_sum2(s);
    if (lane == 0) sh[wid] = s;
    __syncthreads();
    if (tid == 0) {
        float t = 0.0f;
        for (int i = 0; i < nw; ++i) t += sh[i];
        sh[0] = t / (float)S;
    }
    __syncthreads();
    float m = sh[0];
    /* pass 2: centered variance */
    float v2 = 0.0f;
    for (int i = tid; i < S; i += nt) { float d = xr[i] - m; v2 += d * d; }
    v2 = r233_warp_sum2(v2);
    __syncthreads();
    if (lane == 0) sh[wid] = v2;
    __syncthreads();
    if (tid == 0) {
        float t = 0.0f;
        for (int i = 0; i < nw; ++i) t += sh[i];
        float var = t / (float)S;
        float rs = rsqrtf(var + eps);
        mean[r] = m;
        rstd[r] = rs;
        sh[0] = rs;
    }
    __syncthreads();
    float rs = sh[0];
    int c = r % C;
    float ww = 1.0f, bb = 0.0f;
    if (has_affine) { ww = w[c]; bb = b[c]; }
    float scale = rs * ww;
    float shift = bb - m * scale;
    for (int i = tid; i < S; i += nt) yr[i] = xr[i] * scale + shift;
}

extern "C" __global__ void r233_instancenorm_bwd(
    const float* __restrict__ g, const float* __restrict__ x,
    const float* __restrict__ mean, const float* __restrict__ rstd,
    const float* __restrict__ w,
    float* __restrict__ dx, float* __restrict__ dw_row, float* __restrict__ db_row,
    int rows, int S, int C, int has_affine) {
    __shared__ float sh[64];
    int r = (int)blockIdx.x;
    if (r >= rows || S <= 0) return;
    const float* gr = g + (long long)r * S;
    const float* xr = x + (long long)r * S;
    float* dxr = dx + (long long)r * S;
    int tid = (int)threadIdx.x;
    int nt = (int)blockDim.x;
    int nw = (nt + 31) >> 5;
    int lane = tid & 31, wid = tid >> 5;
    float m = mean[r], rs = rstd[r];
    int c = r % C;
    float ww = 1.0f;
    if (has_affine) ww = w[c];
    float s1 = 0.0f, s2 = 0.0f;
    for (int i = tid; i < S; i += nt) {
        float gg = gr[i];
        float xh = (xr[i] - m) * rs;
        s1 += gg;
        s2 += gg * xh;
    }
    s1 = r233_warp_sum2(s1);
    s2 = r233_warp_sum2(s2);
    __syncthreads();
    if (lane == 0) { sh[wid] = s1; sh[32 + wid] = s2; }
    __syncthreads();
    if (tid == 0) {
        float t1 = 0.0f, t2 = 0.0f;
        for (int i = 0; i < nw; ++i) { t1 += sh[i]; t2 += sh[32 + i]; }
        sh[0] = t1 / (float)S;
        sh[1] = t2 / (float)S;
        dw_row[r] = t2;
        db_row[r] = t1;
    }
    __syncthreads();
    float mg = sh[0], mgx = sh[1];
    float scale = ww * rs;
    for (int i = tid; i < S; i += nt) {
        float gg = gr[i];
        float xh = (xr[i] - m) * rs;
        dxr[i] = scale * (gg - mg - xh * mgx);
    }
}

extern "C" __global__ void r233_instancenorm_affine_bwd(
    const float* __restrict__ dw_row, const float* __restrict__ db_row,
    float* __restrict__ dw, float* __restrict__ db, int N, int C) {
    int c = (int)blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float a = 0.0f, bsum = 0.0f;
    for (int n = 0; n < N; ++n) {
        int r = n * C + c;
        a += dw_row[r];
        bsum += db_row[r];
    }
    dw[c] = a;
    db[c] = bsum;
}
"""

_PAD_SOURCE = r"""
/* ── R235: native pad（reflect / replicate，2D；1D 经 H=1 视图复用） ──
 * x: [B,H,W]（B 为任意前导维展平），y: [B,OH,OW]；mode: 0=reflect, 1=replicate。
 * fwd：输出中心映射到输入坐标（reflect 单次反弹；Python 侧保证 pad < L；L<=1 全部映射 0）。
 * bwd：输入中心 gather 所有映射到该输入位置的输出梯度（reflect 每维至多 3 个原像点，
 *      replicate 为连续区间）；确定性累加，无 atomic、无需清零。
 */
__device__ __forceinline__ int r233_pad_src(int o, int p0, int L, int mode) {
    if (L <= 1) return 0;
    int raw = o - p0;
    if (mode == 1) {
        if (raw < 0) raw = 0;
        if (raw > L - 1) raw = L - 1;
        return raw;
    }
    if (raw < 0) raw = -raw;
    if (raw > L - 1) raw = 2 * (L - 1) - raw;
    return raw;
}

extern "C" __global__ void r233_pad2d_fwd(
    const float* __restrict__ x, float* __restrict__ y,
    int B, int H, int W, int OH, int OW, int pl, int pt, int mode) {
    long long total = (long long)B * OH * OW;
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int ow = (int)(idx % OW);
    long long q = idx / OW;
    int oh = (int)(q % OH);
    int b = (int)(q / OH);
    int ih = r233_pad_src(oh, pt, H, mode);
    int iw = r233_pad_src(ow, pl, W, mode);
    y[idx] = x[((long long)b * H + ih) * W + iw];
}

/* 输入坐标 ih 在输出维上的原像：写至多 3 个区间 [lo,hi]。
 * replicate：1 个连续区间（边界行/列可能被多个输出位置复制）；
 * reflect：主体 1 个点 + 顶部/底部各至多 1 个镜像点。 */
__device__ __forceinline__ int r233_pad_bwd_ranges(
    int ih, int p0, int p1, int L, int mode, int* lo, int* hi) {
    int O = L + p0 + p1;
    if (L <= 1) { lo[0] = 0; hi[0] = O - 1; return 1; }
    if (mode == 1) {
        if (ih == 0) { lo[0] = 0; hi[0] = p0; }
        else if (ih == L - 1) { lo[0] = p0 + L - 1; hi[0] = O - 1; }
        else { lo[0] = p0 + ih; hi[0] = p0 + ih; }
        return 1;
    }
    int n = 0;
    lo[n] = p0 + ih; hi[n] = p0 + ih; ++n;
    if (ih >= 1 && ih <= p0) { lo[n] = p0 - ih; hi[n] = p0 - ih; ++n; }
    if (ih >= L - 1 - p1 && ih <= L - 2) {
        lo[n] = p0 + 2 * (L - 1) - ih; hi[n] = lo[n]; ++n;
    }
    return n;
}

extern "C" __global__ void r233_pad2d_bwd(
    const float* __restrict__ g, float* __restrict__ dx,
    int B, int H, int W, int OH, int OW,
    int pl, int pr, int pt, int pb, int mode) {
    long long total = (long long)B * H * W;
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int iw = (int)(idx % W);
    long long q = idx / W;
    int ih = (int)(q % H);
    int b = (int)(q / H);
    int rlo[3], rhi[3], clo[3], chi[3];
    int rn = r233_pad_bwd_ranges(ih, pt, pb, H, mode, rlo, rhi);
    int cn = r233_pad_bwd_ranges(iw, pl, pr, W, mode, clo, chi);
    const float* gb = g + (long long)b * OH * OW;
    float acc = 0.0f;
    for (int a = 0; a < rn; ++a)
        for (int c = 0; c < cn; ++c)
            for (int oh = rlo[a]; oh <= rhi[a]; ++oh)
                for (int ow = clo[c]; ow <= chi[c]; ++ow)
                    acc += gb[(long long)oh * OW + ow];
    dx[idx] = acc;
}
"""

_WINDOW_SOURCE = r"""
/* ── R235: native Tensor.unfold（任意维滑窗）+ glu（沿任意维对半切门控） ── */
extern "C" __global__ void r233_unfold_fwd(
    const float* __restrict__ x, float* __restrict__ y,
    int outer, int L, int inner, int out_len, int k, int step) {
    long long total = (long long)outer * out_len * inner * k;
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int r = (int)(idx % k);
    long long q = idx / k;
    int j = (int)(q % inner);
    q /= inner;
    int t = (int)(q % out_len);
    int o = (int)(q / out_len);
    long long src = ((long long)o * L + (long long)t * step + r) * inner + j;
    y[idx] = x[src];
}

/* 输入中心 gather：dx[o,l,j] = Σ_r g[o, (l-r)/step, j, r]（r 满足 (l-r)%step==0 且窗口合法）。
 * 确定性、无 atomic、无需清零。 */
extern "C" __global__ void r233_unfold_bwd(
    const float* __restrict__ g, float* __restrict__ dx,
    int outer, int L, int inner, int out_len, int k, int step) {
    long long total = (long long)outer * L * inner;
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int j = (int)(idx % inner);
    long long q = idx / inner;
    int l = (int)(q % L);
    int o = (int)(q / L);
    float acc = 0.0f;
    for (int r = 0; r < k; ++r) {
        int rem = l - r;
        if (rem >= 0 && rem % step == 0) {
            int t = rem / step;
            if (t < out_len) {
                long long gi = (((long long)o * out_len + t) * inner + j) * k + r;
                acc += g[gi];
            }
        }
    }
    dx[idx] = acc;
}

extern "C" __global__ void r233_glu_fwd(
    const float* __restrict__ x, float* __restrict__ y,
    int outer, int half, int inner) {
    long long total = (long long)outer * half * inner;
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int j = (int)(idx % inner);
    long long q = idx / inner;
    int i = (int)(q % half);
    int o = (int)(q / half);
    long long base = ((long long)o * (2 * half) + i) * inner + j;
    float a = x[base];
    float b = x[base + (long long)half * inner];
    float s = 1.0f / (1.0f + expf(-b));
    y[idx] = a * s;
}

extern "C" __global__ void r233_glu_bwd(
    const float* __restrict__ x, const float* __restrict__ g, float* __restrict__ dx,
    int outer, int half, int inner) {
    long long total = (long long)outer * half * inner;
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int j = (int)(idx % inner);
    long long q = idx / inner;
    int i = (int)(q % half);
    int o = (int)(q / half);
    long long base = ((long long)o * (2 * half) + i) * inner + j;
    float a = x[base];
    float b = x[base + (long long)half * inner];
    float s = 1.0f / (1.0f + expf(-b));
    float gg = g[idx];
    dx[base] = gg * s;
    dx[base + (long long)half * inner] = gg * a * s * (1.0f - s);
}

/* ── R238: native overlap-add（istft 用；frames [B,T,K] → out [B,Lout]） ──
 * out[b,p] = Σ_{t: 0<=p-t*hop<K} frames[b,t,p-t*hop]，Lout=(T-1)*hop+K；
 * 反向 dframes[b,t,q] = g[b, t*hop+q]（每个 frames 元素只贡献到一个输出位置，
 * 确定性 gather、无 atomic）。替代 J 次 pad+add 编排。
 */
extern "C" __global__ void r233_overlap_add_fwd(
    const float* __restrict__ frames, float* __restrict__ out,
    int B, int Tn, int K, int hop, int Lout) {
    long long total = (long long)B * Lout;
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int p = (int)(idx % Lout);
    int b = (int)(idx / Lout);
    const float* fb = frames + (long long)b * Tn * K;
    // p < K 时 t=0 必有效（q=p<K）；C 整数除法向零截断，不能直接对负的 (p-K) 做 /hop+1
    int t_lo = (p >= K) ? ((p - K) / hop + 1) : 0;
    int t_hi = p / hop;
    if (t_hi > Tn - 1) t_hi = Tn - 1;
    float acc = 0.0f;
    for (int t = t_lo; t <= t_hi; ++t) acc += fb[(long long)t * K + (p - t * hop)];
    out[idx] = acc;
}

extern "C" __global__ void r233_overlap_add_bwd(
    const float* __restrict__ g, float* __restrict__ dframes,
    int B, int Tn, int K, int hop, int Lout) {
    long long total = (long long)B * Tn * K;
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int q = (int)(idx % K);
    long long s = idx / K;
    int t = (int)(s % Tn);
    int b = (int)(s / Tn);
    int p = t * hop + q;
    dframes[idx] = (p < Lout) ? g[(long long)b * Lout + p] : 0.0f;
}
"""

_BICUBIC_SOURCE = r"""
/* ── R236: native bicubic 2D（PyTorch 语义：4-tap cubic，A=-0.75；可分离两趟） ──
 * 1) r233_bicubic_axis：对每条轴预计算每个输出坐标的 4 个 tap 下标 + 4 个权重
 *    （src = scale*(o+0.5)-0.5 或 align_corners 下 scale*o；tap 裁剪到 [0,in_s-1]；
 *     权重取 c2(t+1), c1(t), c1(1-t), c2(2-t)）。
 * 2) r233_bicubic_h_fwd：沿 W 插值 x[NC,H,W] → tmp[NC,H,OW]（4 读 1 写）。
 * 3) r233_bicubic_v_fwd：沿 H 插值 tmp[NC,H,OW] → y[NC,OH,OW]。
 * 反向（输入中心 gather，确定性、无 atomic）：
 * 4) r233_bicubic_v_bwd：g[NC,OH,OW] → dtmp[NC,H,OW]；对每个输入行 h 枚举可能包含 h 的
 *    输出行 oh，把重复 tap 的权重相加 wsum=Σ_{t: tap==h} w_t，再累加 g*wsum。
 * 5) r233_bicubic_h_bwd：dtmp[NC,H,OW] → dx[NC,H,W]（同理沿 W）。
 */
__device__ __forceinline__ void r233_cubic_w(float t, float* w) {
    const float A = -0.75f;
    float z0 = t + 1.0f, z2 = 1.0f - t, z3 = 2.0f - t;
    w[0] = ((A * z0 - 5.0f * A) * z0 + 8.0f * A) * z0 - 4.0f * A;
    w[1] = ((A + 2.0f) * t - (A + 3.0f)) * t * t + 1.0f;
    w[2] = ((A + 2.0f) * z2 - (A + 3.0f)) * z2 * z2 + 1.0f;
    w[3] = ((A * z3 - 5.0f * A) * z3 + 8.0f * A) * z3 - 4.0f * A;
}

extern "C" __global__ void r233_bicubic_axis(
    float* __restrict__ taps, float* __restrict__ wts,
    int in_s, int out_s, float scale, int ac) {
    int o = (int)blockIdx.x * blockDim.x + threadIdx.x;
    if (o >= out_s) return;
    float src;
    if (ac) src = (out_s > 1) ? scale * (float)o : 0.0f;
    else src = scale * ((float)o + 0.5f) - 0.5f;
    int i0 = (int)floorf(src);
    float frac = src - (float)i0;
    float w[4];
    r233_cubic_w(frac, w);
    int raw[4] = {i0 - 1, i0, i0 + 1, i0 + 2};
    int b = 4 * o;
    for (int k = 0; k < 4; ++k) {
        int v = raw[k];
        if (v < 0) v = 0;
        if (v > in_s - 1) v = in_s - 1;
        taps[b + k] = (float)v;
        wts[b + k] = w[k];
    }
}

extern "C" __global__ void r233_bicubic_h_fwd(
    const float* __restrict__ x, const float* __restrict__ tapsW,
    const float* __restrict__ wtsW, float* __restrict__ tmp,
    int NC, int H, int W, int OW) {
    long long total = (long long)NC * H * OW;
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int ow = (int)(idx % OW);
    long long q = idx / OW;
    int h = (int)(q % H);
    int nc = (int)(q / H);
    const float* xr = x + ((long long)nc * H + h) * W;
    int b = 4 * ow;
    float v = wtsW[b] * xr[(int)tapsW[b]]
            + wtsW[b + 1] * xr[(int)tapsW[b + 1]]
            + wtsW[b + 2] * xr[(int)tapsW[b + 2]]
            + wtsW[b + 3] * xr[(int)tapsW[b + 3]];
    tmp[idx] = v;
}

extern "C" __global__ void r233_bicubic_v_fwd(
    const float* __restrict__ tmp, const float* __restrict__ tapsH,
    const float* __restrict__ wtsH, float* __restrict__ y,
    int NC, int H, int OW, int OH) {
    long long total = (long long)NC * OH * OW;
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int ow = (int)(idx % OW);
    long long q = idx / OW;
    int oh = (int)(q % OH);
    int nc = (int)(q / OH);
    const float* tp = tmp + (long long)nc * H * OW;
    int b = 4 * oh;
    float v = wtsH[b] * tp[(long long)(int)tapsH[b] * OW + ow]
            + wtsH[b + 1] * tp[(long long)(int)tapsH[b + 1] * OW + ow]
            + wtsH[b + 2] * tp[(long long)(int)tapsH[b + 2] * OW + ow]
            + wtsH[b + 3] * tp[(long long)(int)tapsH[b + 3] * OW + ow];
    y[idx] = v;
}

/* 输入坐标 ih 可能命中的输出坐标范围（含 ±1 余量；精确性由 taps 匹配保证）。 */
__device__ __forceinline__ void r233_bicubic_obounds(
    int ih, int out_s, float scale, int ac, int* lo, int* hi) {
    if (scale <= 0.0f) { *lo = 0; *hi = out_s - 1; return; }
    float a = (float)(ih - 2), b = (float)(ih + 2);
    float l, h;
    if (ac) {
        l = a / scale - 1.0f;
        h = b / scale + 1.0f;
    } else {
        l = (a + 0.5f) / scale - 1.5f;
        h = (b + 0.5f) / scale + 0.5f;
    }
    int il = (int)floorf(l);
    int ihh = (int)ceilf(h);
    if (il < 0) il = 0;
    if (ihh > out_s - 1) ihh = out_s - 1;
    if (ihh < il) { il = 0; ihh = out_s - 1; }
    *lo = il;
    *hi = ihh;
}

extern "C" __global__ void r233_bicubic_v_bwd(
    const float* __restrict__ g, const float* __restrict__ tapsH,
    const float* __restrict__ wtsH, float* __restrict__ dtmp,
    int NC, int H, int OW, int OH, float scale_h, int ac_h) {
    long long total = (long long)NC * H * OW;
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int ow = (int)(idx % OW);
    long long q = idx / OW;
    int h = (int)(q % H);
    int nc = (int)(q / H);
    int lo, hi;
    r233_bicubic_obounds(h, OH, scale_h, ac_h, &lo, &hi);
    const float* gb = g + (long long)nc * OH * OW;
    float acc = 0.0f;
    for (int oh = lo; oh <= hi; ++oh) {
        int b = 4 * oh;
        float wsum = 0.0f;
        if ((int)tapsH[b] == h) wsum += wtsH[b];
        if ((int)tapsH[b + 1] == h) wsum += wtsH[b + 1];
        if ((int)tapsH[b + 2] == h) wsum += wtsH[b + 2];
        if ((int)tapsH[b + 3] == h) wsum += wtsH[b + 3];
        if (wsum != 0.0f) acc += gb[(long long)oh * OW + ow] * wsum;
    }
    dtmp[idx] = acc;
}

extern "C" __global__ void r233_bicubic_h_bwd(
    const float* __restrict__ dtmp, const float* __restrict__ tapsW,
    const float* __restrict__ wtsW, float* __restrict__ dx,
    int NC, int H, int W, int OW, float scale_w, int ac_w) {
    long long total = (long long)NC * H * W;
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int iw = (int)(idx % W);
    long long q = idx / W;
    int h = (int)(q % H);
    int nc = (int)(q / H);
    int lo, hi;
    r233_bicubic_obounds(iw, OW, scale_w, ac_w, &lo, &hi);
    const float* tb = dtmp + ((long long)nc * H + h) * OW;
    float acc = 0.0f;
    for (int ow = lo; ow <= hi; ++ow) {
        int b = 4 * ow;
        float wsum = 0.0f;
        if ((int)tapsW[b] == iw) wsum += wtsW[b];
        if ((int)tapsW[b + 1] == iw) wsum += wtsW[b + 1];
        if ((int)tapsW[b + 2] == iw) wsum += wtsW[b + 2];
        if ((int)tapsW[b + 3] == iw) wsum += wtsW[b + 3];
        if (wsum != 0.0f) acc += tb[ow] * wsum;
    }
    dx[idx] = acc;
}
"""

_FFT_SOURCE = r"""
/* ── R239: native radix-2 FFT（power-of-2 N ≤ 4096；一块处理一行，动态 shared 8*N 字节）──
 * 约定：dir=+1 → 正变换 e^{-i 2πkt/N}（未归一化）；dir=-1 → 逆变换 e^{+i 2πkt/N}（未归一化）。
 * r233_fft_inplace：自然序输入 → 位反转置换 → 迭代 DIT 蝶形（每级 __syncthreads）。
 */
__device__ __forceinline__ void r233_fft_inplace(float* sm, int N, int tid, int nt, int dir) {
    int bits = 0;
    while ((1 << bits) < N) ++bits;
    for (int i = tid; i < N; i += nt) {
        int r = 0, v = i;
        for (int b = 0; b < bits; ++b) { r = (r << 1) | (v & 1); v >>= 1; }
        if (i < r) {
            float tr = sm[2 * i], ti = sm[2 * i + 1];
            sm[2 * i] = sm[2 * r]; sm[2 * i + 1] = sm[2 * r + 1];
            sm[2 * r] = tr; sm[2 * r + 1] = ti;
        }
    }
    __syncthreads();
    for (int len = 2; len <= N; len <<= 1) {
        int half = len >> 1;
        float ang = (float)dir * (-6.2831853071795864769f / (float)len);
        for (int j = tid; j < (N >> 1); j += nt) {
            int blk = j / half;
            int k = j - blk * half;
            int base = blk * len;
            float s, c;
            sincosf(ang * (float)k, &s, &c);
            int a = base + k;
            int b = a + half;
            float ar = sm[2 * a], ai = sm[2 * a + 1];
            float br = sm[2 * b], bi = sm[2 * b + 1];
            float tr = br * c - bi * s;
            float ti = br * s + bi * c;
            sm[2 * a] = ar + tr; sm[2 * a + 1] = ai + ti;
            sm[2 * b] = ar - tr; sm[2 * b + 1] = ai - ti;
        }
        __syncthreads();
    }
}

/* 实数输入 → 打包输出 [M,F,2]（onesided: F=N/2+1，否则 F=N）；输出乘 scale。 */
extern "C" __global__ void r233_fft_fwd(
    const float* __restrict__ x_re, const float* __restrict__ x_im,
    float* __restrict__ out, int M, int N, int onesided, float scale, int has_im) {
    extern __shared__ float sm[];
    int m = (int)blockIdx.x;
    if (m >= M) return;
    int tid = (int)threadIdx.x, nt = (int)blockDim.x;
    const float* xr = x_re + (long long)m * N;
    const float* xi = x_im + (long long)m * N;
    for (int i = tid; i < N; i += nt) {
        sm[2 * i] = xr[i];
        sm[2 * i + 1] = has_im ? xi[i] : 0.0f;
    }
    __syncthreads();
    r233_fft_inplace(sm, N, tid, nt, 1);
    int F = onesided ? (N / 2 + 1) : N;
    float* o = out + (long long)m * F * 2;
    for (int k = tid; k < F; k += nt) {
        o[2 * k] = sm[2 * k] * scale;
        o[2 * k + 1] = sm[2 * k + 1] * scale;
    }
}

/* 正变换的伴随（rfft/fft 反向）：输入打包梯度 [M,F_in,2]，零填充到 N，
 * 做未归一化逆变换（e^{+iθ}），输出实部 * scale；out_packed=1 时输出完整实/虚部 [M,N,2]。 */
extern "C" __global__ void r233_fft_adjoint(
    const float* __restrict__ g, float* __restrict__ out,
    int M, int N, int F_in, float scale, int out_packed) {
    extern __shared__ float sm[];
    int m = (int)blockIdx.x;
    if (m >= M) return;
    int tid = (int)threadIdx.x, nt = (int)blockDim.x;
    const float* gm = g + (long long)m * F_in * 2;
    for (int k = tid; k < N; k += nt) {
        if (k < F_in) { sm[2 * k] = gm[2 * k]; sm[2 * k + 1] = gm[2 * k + 1]; }
        else { sm[2 * k] = 0.0f; sm[2 * k + 1] = 0.0f; }
    }
    __syncthreads();
    r233_fft_inplace(sm, N, tid, nt, -1);
    if (out_packed) {
        float* o = out + (long long)m * N * 2;
        for (int t = tid; t < N; t += nt) {
            o[2 * t] = sm[2 * t] * scale;
            o[2 * t + 1] = sm[2 * t + 1] * scale;
        }
    } else {
        float* o = out + (long long)m * N;
        for (int t = tid; t < N; t += nt) o[t] = sm[2 * t] * scale;
    }
}

/* 逆变换（irfft/ifft 前向）：打包输入 [M,F_in,2]；
 * onesided=1：Hermitian 扩展到 N 点（偶数 N 的 Nyquist 不重复）；onesided=0：要求 F_in==N。
 * 输出实数 [M,N] = Re(IFFT_unscaled) * base_scale。 */
extern "C" __global__ void r233_ifft_fwd(
    const float* __restrict__ in, float* __restrict__ out,
    int M, int N, int F_in, int onesided, float base_scale) {
    extern __shared__ float sm[];
    int m = (int)blockIdx.x;
    if (m >= M) return;
    int tid = (int)threadIdx.x, nt = (int)blockDim.x;
    const float* im = in + (long long)m * F_in * 2;
    for (int k = tid; k < N; k += nt) {
        if (k < F_in) { sm[2 * k] = im[2 * k]; sm[2 * k + 1] = im[2 * k + 1]; }
        else { sm[2 * k] = 0.0f; sm[2 * k + 1] = 0.0f; }
    }
    __syncthreads();
    if (onesided) {
        int kmax = (N % 2 == 0) ? (F_in - 2) : (F_in - 1);
        for (int k = 1 + tid; k <= kmax; k += nt) {
            sm[2 * (N - k)] = sm[2 * k];
            sm[2 * (N - k) + 1] = -sm[2 * k + 1];
        }
        __syncthreads();
    }
    r233_fft_inplace(sm, N, tid, nt, -1);
    float* o = out + (long long)m * N;
    for (int t = tid; t < N; t += nt) o[t] = sm[2 * t] * base_scale;
}

/* 逆变换的伴随（irfft/ifft 反向）：实数梯度 g [M,N] → 打包梯度 [M,F_out,2]；
 * onesided=1：FFT_unscaled(g) 前 F 项乘 base*s_k（s_k：DC/Nyquist 为 1，其余 2）；
 * onesided=0（ifft，F_out=N）：全部乘 base。 */
extern "C" __global__ void r233_ifft_adjoint(
    const float* __restrict__ g, float* __restrict__ out,
    int M, int N, int F_out, int onesided, float base_scale) {
    extern __shared__ float sm[];
    int m = (int)blockIdx.x;
    if (m >= M) return;
    int tid = (int)threadIdx.x, nt = (int)blockDim.x;
    const float* gm = g + (long long)m * N;
    for (int t = tid; t < N; t += nt) {
        sm[2 * t] = gm[t];
        sm[2 * t + 1] = 0.0f;
    }
    __syncthreads();
    r233_fft_inplace(sm, N, tid, nt, 1);
    float* o = out + (long long)m * F_out * 2;
    for (int k = tid; k < F_out; k += nt) {
        float sc = base_scale;
        if (onesided && k >= 1 && !((N % 2 == 0) && k == F_out - 1)) sc = 2.0f * base_scale;
        o[2 * k] = sm[2 * k] * sc;
        o[2 * k + 1] = sm[2 * k + 1] * sc;
    }
}

/* ── R239: STFT 功率/幅值后处理（打包频谱 [...,F,T,2] → [...,F,T]） ──
 * is_mag=1：y=sqrt(re²+im²)，bwd=(g/mag)*(re,im)（mag=0 处梯度置 0 防 NaN）；
 * is_mag=0：y=re²+im²，bwd=2g*(re,im)。单内核替代 unpack+乘+加/开方多步编排。 */
extern "C" __global__ void r233_spec_power_fwd(
    const float* __restrict__ s, float* __restrict__ y, int n, int is_mag) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float re = s[2 * i], im = s[2 * i + 1];
    float p = re * re + im * im;
    y[i] = is_mag ? sqrtf(p) : p;
}

extern "C" __global__ void r233_spec_power_bwd(
    const float* __restrict__ s, const float* __restrict__ g, float* __restrict__ ds,
    int n, int is_mag) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float re = s[2 * i], im = s[2 * i + 1];
    float gg = g[i];
    if (is_mag) {
        float mag = sqrtf(re * re + im * im);
        float inv = (mag > 0.0f) ? (gg / mag) : 0.0f;
        ds[2 * i] = re * inv;
        ds[2 * i + 1] = im * inv;
    } else {
        ds[2 * i] = 2.0f * gg * re;
        ds[2 * i + 1] = 2.0f * gg * im;
    }
}

/* ── R240: 融合原生 STFT（pad 映射 + 分帧 + 加窗 + FFT + 直接写 [B,F,T,2] 布局） ──
 * mode: 0=constant(0) 1=reflect 2=replicate 3=circular；pad=center ? N/2 : 0。
 * fwd：一块处理一帧 (b,t)：把 padded 坐标 p=t*hop+i 映射回原信号（reflect 单次反弹，要求 pad<L）
 *      乘窗后入 shared 复数，做正 FFT，直接按 [B,F,T,2] 写出（省去原 permute）。
 */
__device__ __forceinline__ int r233_stft_src(int q, int L, int mode) {
    if (mode == 1) {
        if (L <= 1) return 0;
        if (q < 0) q = -q;
        if (q >= L) q = 2 * (L - 1) - q;
        return q;
    }
    if (mode == 2) {
        if (q < 0) q = 0;
        if (q > L - 1) q = L - 1;
        return q;
    }
    if (mode == 3) {
        q %= L;
        if (q < 0) q += L;
        return q;
    }
    return q;
}

extern "C" __global__ void r233_stft_fwd(
    const float* __restrict__ x, const float* __restrict__ win,
    float* __restrict__ out, int B, int L, int N, int hop, int Tn,
    int F, int pad, int mode, float scale) {
    extern __shared__ float sm[];
    int blk = (int)blockIdx.x;
    int b = blk / Tn;
    int t = blk - b * Tn;
    if (b >= B) return;
    int tid = (int)threadIdx.x, nt = (int)blockDim.x;
    const float* xb = x + (long long)b * L;
    int p0 = t * hop - pad;
    for (int i = tid; i < N; i += nt) {
        int p = p0 + i;
        float v = 0.0f;
        if (mode == 0) {
            if (p >= 0 && p < L) v = xb[p];
        } else {
            v = xb[r233_stft_src(p, L, mode)];
        }
        sm[2 * i] = v * win[i];
        sm[2 * i + 1] = 0.0f;
    }
    __syncthreads();
    r233_fft_inplace(sm, N, tid, nt, 1);
    float* o = out + (long long)b * F * Tn * 2;
    for (int k = tid; k < F; k += nt) {
        o[((long long)k * Tn + t) * 2] = sm[2 * k] * scale;
        o[((long long)k * Tn + t) * 2 + 1] = sm[2 * k + 1] * scale;
    }
}

/* 反向第 1 步：g [B,F,T,2] → dtw [B,T,N]（每帧零填充逆变换伴随 × scale × window）。 */
extern "C" __global__ void r233_stft_bwd_frames(
    const float* __restrict__ g, const float* __restrict__ win,
    float* __restrict__ dtw, int B, int Tn, int N, int F, float scale) {
    extern __shared__ float sm[];
    int blk = (int)blockIdx.x;
    int b = blk / Tn;
    int t = blk - b * Tn;
    if (b >= B) return;
    int tid = (int)threadIdx.x, nt = (int)blockDim.x;
    const float* gb = g + (long long)b * F * Tn * 2;
    for (int k = tid; k < N; k += nt) {
        if (k < F) {
            sm[2 * k] = gb[((long long)k * Tn + t) * 2];
            sm[2 * k + 1] = gb[((long long)k * Tn + t) * 2 + 1];
        } else {
            sm[2 * k] = 0.0f;
            sm[2 * k + 1] = 0.0f;
        }
    }
    __syncthreads();
    r233_fft_inplace(sm, N, tid, nt, -1);
    float* o = dtw + ((long long)b * Tn + t) * N;
    for (int i = tid; i < N; i += nt) o[i] = sm[2 * i] * scale * win[i];
}

/* 反向第 2 步（输入中心确定性 gather）：dtw [B,T,N] → dx [B,L]。
 * 对输入位置 q 求所有映射到它的 padded 位置 p 的原像（reflect ≤3 点；replicate 连续区间；
 * circular 每 L 一点），再枚举覆盖 p 的帧 t（p-N < t*hop <= p），累加 dtw[t, p-t*hop]。 */
__device__ __forceinline__ float r233_stft_dx_at(
    const float* dtw_b, int p, int N, int hop, int Tn) {
    if (p < 0) return 0.0f;
    int t_lo = (p >= N) ? ((p - N) / hop + 1) : 0;
    int t_hi = p / hop;
    if (t_hi > Tn - 1) t_hi = Tn - 1;
    if (t_lo > t_hi) return 0.0f;
    float acc = 0.0f;
    for (int t = t_lo; t <= t_hi; ++t) acc += dtw_b[(long long)t * N + (p - t * hop)];
    return acc;
}

extern "C" __global__ void r233_stft_bwd_dx(
    const float* __restrict__ dtw, float* __restrict__ dx,
    int B, int L, int N, int hop, int Tn, int pad, int mode) {
    long long total = (long long)B * L;
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int q = (int)(idx % L);
    int b = (int)(idx / L);
    const float* dtw_b = dtw + (long long)b * Tn * N;
    int Pmax = L + 2 * pad;
    float acc = 0.0f;
    if (mode == 0) {
        acc = r233_stft_dx_at(dtw_b, q + pad, N, hop, Tn);
    } else if (mode == 1) {
        if (L <= 1) {
            for (int p = 0; p < Pmax; ++p) acc += r233_stft_dx_at(dtw_b, p, N, hop, Tn);
        } else {
            acc += r233_stft_dx_at(dtw_b, pad + q, N, hop, Tn);
            if (q >= 1 && q <= pad) acc += r233_stft_dx_at(dtw_b, pad - q, N, hop, Tn);
            if (q >= L - 1 - pad && q <= L - 2)
                acc += r233_stft_dx_at(dtw_b, pad + 2 * (L - 1) - q, N, hop, Tn);
        }
    } else if (mode == 2) {
        int lo, hi;
        if (L <= 1) { lo = 0; hi = Pmax - 1; }
        else if (q == 0) { lo = 0; hi = pad; }
        else if (q == L - 1) { lo = pad + L - 1; hi = Pmax - 1; }
        else { lo = hi = pad + q; }
        for (int p = lo; p <= hi; ++p) acc += r233_stft_dx_at(dtw_b, p, N, hop, Tn);
    } else {
        int p_start = (q + pad) % L;
        for (int p = p_start; p < Pmax; p += L) acc += r233_stft_dx_at(dtw_b, p, N, hop, Tn);
    }
    dx[idx] = acc;
}

/* ── R241: 融合原生 iSTFT（帧级逆 FFT（Hermitian 扩展）× base × window → overlap-add / NOLA 归一）──
 * fwd 第 1 步：spec [B,F,T,2] → fw [B,T,N]，fw[b,t,i] = Re(IFFT_unscaled(Hermitian(spec_frame))) * base * win[i]；
 * fwd 第 2 步：fw + win → wave [B,L]（输出坐标 p 对应 full 坐标 p_full=p+start；
 *              p_full>=full 写 0（length 超出全长的尾部补零）；num=Σ_t fw[t,p_full-t*hop]，
 *              den=Σ_t win[p_full-t*hop]²，wave=num/den；NOLA 校验在 Python 侧用缓存 numpy 分母完成）。
 * bwd 第 1 步：g [B,L] → dfw [B,T,N]（每 (b,t,i) 求 p_full=t*hop+i；有效时 g/den，否则 0）；
 * bwd 第 2 步：dfw → dspec [B,F,T,2]（dfw*win*base 做实部正 FFT_unscaled，乘 s_k；s_k 同 irfft 反向）。
 */
extern "C" __global__ void r233_istft_frames(
    const float* __restrict__ spec, const float* __restrict__ win,
    float* __restrict__ fw, int B, int Tn, int N, int F, int onesided, float base) {
    extern __shared__ float sm[];
    int blk = (int)blockIdx.x;
    int b = blk / Tn;
    int t = blk - b * Tn;
    if (b >= B) return;
    int tid = (int)threadIdx.x, nt = (int)blockDim.x;
    const float* sb = spec + (long long)b * F * Tn * 2;
    for (int k = tid; k < N; k += nt) {
        if (k < F) {
            sm[2 * k] = sb[((long long)k * Tn + t) * 2];
            sm[2 * k + 1] = sb[((long long)k * Tn + t) * 2 + 1];
        } else {
            sm[2 * k] = 0.0f;
            sm[2 * k + 1] = 0.0f;
        }
    }
    __syncthreads();
    if (onesided) {
        int kmax = (N % 2 == 0) ? (F - 2) : (F - 1);
        for (int k = 1 + tid; k <= kmax; k += nt) {
            sm[2 * (N - k)] = sm[2 * k];
            sm[2 * (N - k) + 1] = -sm[2 * k + 1];
        }
        __syncthreads();
    }
    r233_fft_inplace(sm, N, tid, nt, -1);
    float* o = fw + ((long long)b * Tn + t) * N;
    for (int i = tid; i < N; i += nt) o[i] = sm[2 * i] * base * win[i];
}

extern "C" __global__ void r233_istft_ola(
    const float* __restrict__ fw, const float* __restrict__ win,
    float* __restrict__ wave, int B, int Tn, int N, int hop, int start, int full, int L) {
    long long total = (long long)B * L;
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int p = (int)(idx % L);
    int b = (int)(idx / L);
    int p_full = p + start;
    if (p_full >= full) { wave[idx] = 0.0f; return; }
    int t_lo = (p_full >= N) ? ((p_full - N) / hop + 1) : 0;
    int t_hi = p_full / hop;
    if (t_hi > Tn - 1) t_hi = Tn - 1;
    const float* fb = fw + (long long)b * Tn * N;
    float num = 0.0f, den = 0.0f;
    for (int t = t_lo; t <= t_hi; ++t) {
        int i = p_full - t * hop;
        num += fb[(long long)t * N + i];
        float w = win[i];
        den += w * w;
    }
    wave[idx] = (den > 0.0f) ? (num / den) : 0.0f;
}

extern "C" __global__ void r233_istft_bwd_ola(
    const float* __restrict__ g, const float* __restrict__ win,
    float* __restrict__ dfw, int B, int Tn, int N, int hop, int start, int full, int L) {
    long long total = (long long)B * Tn * N;
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int i = (int)(idx % N);
    long long q = idx / N;
    int t = (int)(q % Tn);
    int b = (int)(q / Tn);
    int p_full = t * hop + i;
    float v = 0.0f;
    if (p_full >= start && p_full < full && p_full - start < L) {
        int t_lo = (p_full >= N) ? ((p_full - N) / hop + 1) : 0;
        int t_hi = p_full / hop;
        if (t_hi > Tn - 1) t_hi = Tn - 1;
        float den = 0.0f;
        for (int tt = t_lo; tt <= t_hi; ++tt) {
            float w = win[p_full - tt * hop];
            den += w * w;
        }
        if (den > 0.0f) v = g[(long long)b * L + (p_full - start)] / den;
    }
    dfw[idx] = v;
}

extern "C" __global__ void r233_istft_bwd_spec(
    const float* __restrict__ dfw, const float* __restrict__ win,
    float* __restrict__ dspec, int B, int Tn, int N, int F, int onesided, float base) {
    extern __shared__ float sm[];
    int blk = (int)blockIdx.x;
    int b = blk / Tn;
    int t = blk - b * Tn;
    if (b >= B) return;
    int tid = (int)threadIdx.x, nt = (int)blockDim.x;
    const float* fb = dfw + ((long long)b * Tn + t) * N;
    for (int i = tid; i < N; i += nt) {
        sm[2 * i] = fb[i] * win[i] * base;
        sm[2 * i + 1] = 0.0f;
    }
    __syncthreads();
    r233_fft_inplace(sm, N, tid, nt, 1);
    float* o = dspec + (long long)b * F * Tn * 2;
    for (int k = tid; k < F; k += nt) {
        float sc = 1.0f;
        if (onesided && k >= 1 && !((N % 2 == 0) && k == F - 1)) sc = 2.0f;
        o[((long long)k * Tn + t) * 2] = sm[2 * k] * sc;
        o[((long long)k * Tn + t) * 2 + 1] = sm[2 * k + 1] * sc;
    }
}
"""

_AUDIO_SOURCE = r"""
/* ── R239: native Mel 滤波器组投影 ──
 * spec [B,F,T]（f32 连续）× fb [F,M]（常量）→ mel [B,M,T]；
 * fwd：每线程一个 (b,m,t) 线程循环 f 累加；bwd：每线程一个 (b,f,t) 循环 m 累加。
 * fb 视为常量（melscale_fbanks 本身不可微），与现有 mel_spectrogram 语义一致。
 */
extern "C" __global__ void r233_mel_fwd(
    const float* __restrict__ spec, const float* __restrict__ fb,
    float* __restrict__ mel, int B, int F, int T, int M) {
    long long total = (long long)B * M * T;
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int t = (int)(idx % T);
    long long q = idx / T;
    int m = (int)(q % M);
    int b = (int)(q / M);
    const float* sb = spec + (long long)b * F * T;
    float acc = 0.0f;
    for (int f = 0; f < F; ++f) acc += sb[(long long)f * T + t] * fb[(long long)f * M + m];
    mel[idx] = acc;
}

extern "C" __global__ void r233_mel_bwd(
    const float* __restrict__ g, const float* __restrict__ fb,
    float* __restrict__ dspec, int B, int F, int T, int M) {
    long long total = (long long)B * F * T;
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int t = (int)(idx % T);
    long long q = idx / T;
    int f = (int)(q % F);
    int b = (int)(q / F);
    const float* gb = g + (long long)b * M * T;
    float acc = 0.0f;
    for (int m = 0; m < M; ++m) acc += gb[(long long)m * T + t] * fb[(long long)f * M + m];
    dspec[idx] = acc;
}
"""

_SLICE_SOURCE = r"""
/* ── R241: 单轴步长 1 切片 gather / 确定性伴随（其余维全取） ──
 * x 视为 [O, D, I]，切第 1 维 [start, start+R)：
 *   fwd: y[(o*R + r)*I + j] = x[(o*D + start + r)*I + j]
 *   bwd: dx[(o*D + d)*I + j] = (d in [start,start+R)) ? g[(o*R + d-start)*I + j] : 0
 * 单轴步长 1 切片是一一映射：反向零填充 + 写入切片，无 atomic、确定性。
 */
extern "C" __global__ void r233_slice_axis_fwd(
    const float* __restrict__ x, float* __restrict__ y,
    int O, int D, int I, int start, int R) {
    long long total = (long long)O * R * I;
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int j = (int)(idx % I);
    long long q = idx / I;
    int r = (int)(q % R);
    int o = (int)(q / R);
    y[idx] = x[((long long)o * D + start + r) * I + j];
}

extern "C" __global__ void r233_slice_axis_bwd(
    const float* __restrict__ g, float* __restrict__ dx,
    int O, int D, int I, int start, int R) {
    long long total = (long long)O * D * I;
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int j = (int)(idx % I);
    long long q = idx / I;
    int d = (int)(q % D);
    int o = (int)(q / D);
    float v = 0.0f;
    if (d >= start && d < start + R)
        v = g[((long long)o * R + (d - start)) * I + j];
    dx[idx] = v;
}
"""

_GROUP_SOURCES = {}


def _init_groups():
    if _GROUP_SOURCES:
        return
    _GROUP_SOURCES["ewise"] = (_generate_ewise_source(), b"tgai_r233_ewise.cu")
    _GROUP_SOURCES["pool"] = (_POOL_SOURCE, b"tgai_r233_pool.cu")
    _GROUP_SOURCES["reduce"] = (_REDUCE_SOURCE, b"tgai_r233_reduce.cu")
    _GROUP_SOURCES["conv"] = (_CONV_SOURCE, b"tgai_r233_conv.cu")
    _GROUP_SOURCES["norm"] = (_NORM_SOURCE, b"tgai_r233_norm.cu")
    _GROUP_SOURCES["pad"] = (_PAD_SOURCE, b"tgai_r233_pad.cu")
    _GROUP_SOURCES["window"] = (_WINDOW_SOURCE, b"tgai_r233_window.cu")
    _GROUP_SOURCES["resample"] = (_BICUBIC_SOURCE, b"tgai_r233_bicubic.cu")
    _GROUP_SOURCES["fft"] = (_FFT_SOURCE, b"tgai_r233_fft.cu")
    _GROUP_SOURCES["audio"] = (_AUDIO_SOURCE, b"tgai_r233_audio.cu")
    _GROUP_SOURCES["slice"] = (_SLICE_SOURCE, b"tgai_r233_slice.cu")


class NativeKernels:
    """挂在 CudaRuntime 上的原生内核管理器（懒编译、模块/函数缓存、统一发射）。"""

    def __init__(self, rt):
        self.rt = rt
        self._mods = {}          # group -> (module, keep)
        self._failed = {}        # group -> str(error)
        self._launched = set()   # kernel names actually launched
        self._warned = set()

    def _module(self, group):
        hit = self._mods.get(group)
        if hit is not None:
            return hit[0]
        if group in self._failed:
            return None
        src, cu_name = _GROUP_SOURCES[group]
        try:
            mod, keep = self.rt._load_optional_module(src, cu_name)
        except Exception as ex:                       # noqa: BLE001
            self._failed[group] = repr(ex)
            if group not in self._warned:
                self._warned.add(group)
                sys.stderr.write("[native_kernels] 内核组 %r 编译/加载失败，回退旧实现：%r\n"
                                 % (group, ex))
                sys.stderr.flush()
            return None
        self._mods[group] = (mod, keep)
        if not hasattr(self.rt, "_attn_fns"):
            self.rt._attn_fns = {}
        return mod

    def launch(self, group, kernel, grid, block, args, shared=0):
        mod = self._module(group)
        if mod is None:
            return False
        if not hasattr(self.rt, "_attn_fns"):
            self.rt._attn_fns = {}
        self.rt.launch(kernel, grid, block, args, module=mod, shared=shared)
        self._launched.add(kernel)
        return True

    def status(self):
        return {
            "modules": sorted(self._mods.keys()),
            "failed": dict(self._failed),
            "launched": sorted(self._launched),
        }


def _native_disabled():
    return os.environ.get(_NATIVE_ENV, "").strip().lower() in ("1", "true", "yes", "on")


def native_ready():
    """本机 CUDA + 原生内核可用（不是「已加载」；按组懒加载）。"""
    if _native_disabled():
        return False
    try:
        rt = _cuda()
        if rt is None:
            return False
        # R243: 原生内核依赖 CUDA/NVRTC 扩展能力（_load_optional_module/launch/empty）。
        # 非 CUDA 后端（如 TG_BACKEND=numpy_ref）没有这些方法，必须显式判为不可用并
        # 走调用方的组合回退；不能靠「碰巧缺 free_device_bytes 抛 AttributeError」。
        from . import backend as _backend
        if not _backend.supports(rt, "native_kernels"):
            return False
        # 运行时就绪后直接返回 True（避免每次调 cuMemGetInfo 的驱动开销；
        # 未就绪时仍按旧逻辑探测设备可用性）
        if getattr(rt, "ready", False):
            return True
        return bool(rt.free_device_bytes() is not None)
    except Exception:                                 # noqa: BLE001
        return False


def _get_nk():
    rt = _cuda()
    nk = getattr(rt, "_r233_native", None)
    if nk is None:
        nk = NativeKernels(rt)
        setattr(rt, "_r233_native", nk)
    return rt, nk


def native_status():
    """查看原生内核状态（测试/运维用）：enabled, modules, failed, launched。"""
    _init_groups()
    try:
        rt = _cuda()
    except Exception as ex:                           # noqa: BLE001
        return {"available": False, "enabled": not _native_disabled(), "error": repr(ex),
                "modules": [], "failed": {}, "launched": []}
    from . import backend as _backend
    cap = _backend.supports(rt, "native_kernels")
    nk = getattr(rt, "_r233_native", None)
    st = nk.status() if nk is not None else {"modules": [], "failed": {}, "launched": []}
    st["available"] = bool(cap and (getattr(rt, "ready", False)
                                    or rt.free_device_bytes() is not None))
    st["enabled"] = not _native_disabled()
    st["backend"] = getattr(rt, "name", type(rt).__name__)
    st["capability"] = bool(cap)
    return st


def _is_cuda(x):
    return getattr(x, "device", "cpu") == "cuda"


def _c_int(v):
    return (int(v), ctypes.c_int)


def _c_float(v):
    return (float(v), ctypes.c_float)


def _ewise_grid(rt, n, *bufs):
    """返回 (grid, block, kernel_suffix)：n%4==0 且缓冲 16B 对齐 → vec4，否则标量。"""
    if rt._vec4_ok(n, *bufs):
        n4 = n >> 2
        grid = (max(1, (n4 + 255) // 256), 1, 1)
        return grid, (256, 1, 1), "_v4"
    grid = (max(1, (n + 255) // 256), 1, 1)
    return grid, (256, 1, 1), ""


# ═══════════════════════════════════════════════════════════════════════════
# 5. 公共 Python API（供算子实现调用；返回 None 表示回退）
# ═══════════════════════════════════════════════════════════════════════════


def unary(name, input, **params):
    """原生一元算子前向+autograd。CUDA + 原生可用时返回 Tensor；否则返回 None。"""
    spec = UNARY_SPECS.get(name)
    if spec is None:
        raise KeyError("unknown native unary op %r" % (name,))
    x = _as_tensor(input)
    if not _is_cuda(x) or not native_ready():
        return None
    _init_groups()
    rt, nk = _get_nk()
    for p in spec.params:
        if p not in params:
            raise ValueError("native unary %r 需要参数 %r" % (name, p))
    pvals = [(float(params[p]), ctypes.c_float) for p in spec.params]
    xb = x._gpu
    n = int(xb.n)
    out = rt.empty(xb.shape, dtype=np.float32)
    if n > 0:
        grid, block, sfx = _ewise_grid(rt, n, xb, out)
        args = [rt._ptr(xb)] + pvals + [rt._ptr(out), _c_int(n)]
        if not nk.launch("ewise", "%sfwd_%s%s" % (_PREFIX, name, sfx), grid, block, args):
            return None
    need = bool(x.requires_grad)
    out_t = Tensor._from_gpu(out, requires_grad=need, _parents=(x,) if need else ())
    if need:
        def bw(g, grads):
            dx = rt.empty(xb.shape, dtype=np.float32)
            if n > 0:
                grid, block, sfx = _ewise_grid(rt, n, xb, g, dx)
                args_b = ([rt._ptr(xb), rt._ptr(g)] + pvals +
                          [rt._ptr(dx), _c_int(n)])
                if not nk.launch("ewise", "%sbwd_%s%s" % (_PREFIX, name, sfx),
                                 grid, block, args_b):
                    raise RuntimeError("native unary %r backward 模块不可用" % (name,))
            _acc(grads, x, dx)
        out_t._backward = bw
    return out_t


def _pool_common(x, mode, dims):
    """校验并返回 (N, C, spatial_in, spatial_out, kernel, stride, padding) 元组。"""
    return None


def pool2d(x, mode, kernel, stride, padding, count_include_pad=True, divisor_override=None,
           ceil_mode=False):
    """固定 2D 池化原生内核（avg/max）。x: CUDA [N,C,H,W]。返回 Tensor 或 None。"""
    x = _as_tensor(x)
    if not _is_cuda(x) or not native_ready() or len(tuple(x.shape)) != 4:
        return None
    if mode not in ("avg", "max"):
        return None
    N, C, H, W = (int(s) for s in x.shape)
    kh, kw = (int(kernel[0]), int(kernel[1])) if isinstance(kernel, (tuple, list)) else (int(kernel), int(kernel))
    st = kernel if stride is None else stride
    sh, sw = (int(st[0]), int(st[1])) if isinstance(st, (tuple, list)) else (int(st), int(st))
    ph, pw = (int(padding[0]), int(padding[1])) if isinstance(padding, (tuple, list)) else (int(padding), int(padding))
    if kh <= 0 or kw <= 0 or sh <= 0 or sw <= 0:
        return None
    if ceil_mode:
        oh = -((-(H + 2 * ph - kh)) // sh) + 1
        ow = -((-(W + 2 * pw - kw)) // sw) + 1
        if oh > 1 and (oh - 1) * sh >= H + ph:
            oh -= 1
        if ow > 1 and (ow - 1) * sw >= W + pw:
            ow -= 1
    else:
        oh = (H + 2 * ph - kh) // sh + 1
        ow = (W + 2 * pw - kw) // sw + 1
    if oh <= 0 or ow <= 0:
        return None
    _init_groups()
    rt, nk = _get_nk()
    xi = x._gpu
    out_shape = (N, C, oh, ow)
    yb = rt.empty(out_shape, dtype=np.float32)
    need = bool(x.requires_grad)
    if mode == "avg":
        div_ov = -1.0 if divisor_override is None else float(divisor_override)
        cip = 1 if count_include_pad else 0
        geom = [_c_int(N), _c_int(C), _c_int(H), _c_int(W), _c_int(oh), _c_int(ow),
                _c_int(kh), _c_int(kw), _c_int(sh), _c_int(sw), _c_int(ph), _c_int(pw),
                _c_int(cip), _c_float(div_ov)]
        total = N * C * oh * ow
        grid = (max(1, (total + 255) // 256), 1, 1)
        if not nk.launch("pool", _PREFIX + "avgpool2d_fwd", grid, (256, 1, 1),
                         [rt._ptr(xi), rt._ptr(yb)] + geom):
            return None
        out_t = Tensor._from_gpu(yb, requires_grad=need, _parents=(x,) if need else ())
        if need:
            def bw(g, grads):
                dx = rt.empty((N, C, H, W), dtype=np.float32)
                tin = N * C * H * W
                nk.launch("pool", _PREFIX + "avgpool2d_bwd",
                          (max(1, (tin + 255) // 256), 1, 1), (256, 1, 1),
                          [rt._ptr(g), rt._ptr(dx)] + geom)
                _acc(grads, x, dx)
            out_t._backward = bw
        return out_t
    # max
    argb = rt.empty(out_shape, dtype=np.int32)
    geom = [_c_int(N), _c_int(C), _c_int(H), _c_int(W), _c_int(oh), _c_int(ow),
            _c_int(kh), _c_int(kw), _c_int(sh), _c_int(sw), _c_int(ph), _c_int(pw)]
    total = N * C * oh * ow
    grid = (max(1, (total + 255) // 256), 1, 1)
    if not nk.launch("pool", _PREFIX + "maxpool2d_fwd", grid, (256, 1, 1),
                     [rt._ptr(xi), rt._ptr(yb), rt._ptr(argb)] + geom):
        return None
    out_t = Tensor._from_gpu(yb, requires_grad=need, _parents=(x,) if need else ())
    if need:
        def bw(g, grads):
            dx = rt.empty((N, C, H, W), dtype=np.float32)
            tin = N * C * H * W
            nk.launch("pool", _PREFIX + "maxpool2d_bwd",
                      (max(1, (tin + 255) // 256), 1, 1), (256, 1, 1),
                      [rt._ptr(g), rt._ptr(argb), rt._ptr(dx)] + geom)
            _acc(grads, x, dx)
        out_t._backward = bw
    return out_t


def pool1d(x, mode, kernel, stride, padding, count_include_pad=True, divisor_override=None,
           ceil_mode=False):
    """固定 1D 池化原生内核（avg/max）。x: CUDA [N,C,L]。返回 Tensor 或 None。"""
    x = _as_tensor(x)
    if not _is_cuda(x) or not native_ready() or len(tuple(x.shape)) != 3:
        return None
    if mode not in ("avg", "max"):
        return None
    if getattr(x._gpu, "dtype", None) != np.float32:
        return None
    N, C, L = (int(s) for s in x.shape)
    k = int(kernel[0]) if isinstance(kernel, (tuple, list)) else int(kernel)
    st = kernel if stride is None else stride
    s = int(st[0]) if isinstance(st, (tuple, list)) else int(st)
    p = int(padding[0]) if isinstance(padding, (tuple, list)) else int(padding)
    if k <= 0 or s <= 0 or p < 0 or L <= 0 or N <= 0 or C <= 0:
        return None
    if ceil_mode:
        ol = -((-(L + 2 * p - k)) // s) + 1
        if ol > 1 and (ol - 1) * s >= L + p:
            ol -= 1
    else:
        ol = (L + 2 * p - k) // s + 1
    if ol <= 0:
        return None
    NC = N * C
    _init_groups()
    rt, nk = _get_nk()
    xi = x._gpu
    out_shape = (N, C, ol)
    yb = rt.empty(out_shape, dtype=np.float32)
    need = bool(x.requires_grad)
    if mode == "avg":
        div_ov = -1.0 if divisor_override is None else float(divisor_override)
        cip = 1 if count_include_pad else 0
        geom = [_c_int(NC), _c_int(L), _c_int(ol), _c_int(k), _c_int(s), _c_int(p),
                _c_int(cip), _c_float(div_ov)]
        total = NC * ol
        if not nk.launch("pool", _PREFIX + "avgpool1d_fwd",
                         (max(1, (total + 255) // 256), 1, 1), (256, 1, 1),
                         [rt._ptr(xi), rt._ptr(yb)] + geom):
            return None
        out_t = Tensor._from_gpu(yb, requires_grad=need, _parents=(x,) if need else ())
        if need:
            def bw(g, grads):
                dx = rt.empty((N, C, L), dtype=np.float32)
                tin = NC * L
                nk.launch("pool", _PREFIX + "avgpool1d_bwd",
                          (max(1, (tin + 255) // 256), 1, 1), (256, 1, 1),
                          [rt._ptr(g), rt._ptr(dx)] + geom)
                _acc(grads, x, dx)
            out_t._backward = bw
        return out_t
    # max
    argb = rt.empty((NC, ol), dtype=np.int32)
    geom = [_c_int(NC), _c_int(L), _c_int(ol), _c_int(k), _c_int(s), _c_int(p)]
    total = NC * ol
    if not nk.launch("pool", _PREFIX + "maxpool1d_fwd",
                     (max(1, (total + 255) // 256), 1, 1), (256, 1, 1),
                     [rt._ptr(xi), rt._ptr(yb), rt._ptr(argb)] + geom):
        return None
    out_t = Tensor._from_gpu(yb, requires_grad=need, _parents=(x,) if need else ())
    if need:
        def bw(g, grads):
            dx = rt.empty((N, C, L), dtype=np.float32)
            tin = NC * L
            nk.launch("pool", _PREFIX + "maxpool1d_bwd",
                      (max(1, (tin + 255) // 256), 1, 1), (256, 1, 1),
                      [rt._ptr(g), rt._ptr(argb), rt._ptr(dx)] + geom)
            _acc(grads, x, dx)
        out_t._backward = bw
    return out_t


def pool3d(x, mode, kernel, stride, padding, count_include_pad=True, divisor_override=None,
           ceil_mode=False):
    """固定 3D 池化原生内核（avg/max）。x: CUDA [N,C,D,H,W]。返回 Tensor 或 None。"""
    x = _as_tensor(x)
    if not _is_cuda(x) or not native_ready() or len(tuple(x.shape)) != 5:
        return None
    if mode not in ("avg", "max"):
        return None
    N, C, D, H, W = (int(s) for s in x.shape)
    kd, kh, kw = _triple3(kernel)
    st = kernel if stride is None else stride
    sd, sh, sw = _triple3(st)
    pd, ph, pw = _triple3(padding)
    if kd <= 0 or kh <= 0 or kw <= 0 or sd <= 0 or sh <= 0 or sw <= 0:
        return None

    def _osz(n, k, s, p):
        if ceil_mode:
            o = -((-(n + 2 * p - k)) // s) + 1
            if o > 1 and (o - 1) * s >= n + p:
                o -= 1
            return o
        return (n + 2 * p - k) // s + 1
    od, oh, ow = _osz(D, kd, sd, pd), _osz(H, kh, sh, ph), _osz(W, kw, sw, pw)
    if od <= 0 or oh <= 0 or ow <= 0:
        return None
    _init_groups()
    rt, nk = _get_nk()
    xi = x._gpu
    out_shape = (N, C, od, oh, ow)
    yb = rt.empty(out_shape, dtype=np.float32)
    need = bool(x.requires_grad)
    if mode == "avg":
        div_ov = -1.0 if divisor_override is None else float(divisor_override)
        cip = 1 if count_include_pad else 0
        geom = [_c_int(N), _c_int(C), _c_int(D), _c_int(H), _c_int(W),
                _c_int(od), _c_int(oh), _c_int(ow),
                _c_int(kd), _c_int(kh), _c_int(kw), _c_int(sd), _c_int(sh), _c_int(sw),
                _c_int(pd), _c_int(ph), _c_int(pw), _c_int(cip), _c_float(div_ov)]
        total = N * C * od * oh * ow
        grid = (max(1, (total + 255) // 256), 1, 1)
        if not nk.launch("pool", _PREFIX + "avgpool3d_fwd", grid, (256, 1, 1),
                         [rt._ptr(xi), rt._ptr(yb)] + geom):
            return None
        out_t = Tensor._from_gpu(yb, requires_grad=need, _parents=(x,) if need else ())
        if need:
            def bw(g, grads):
                dx = rt.empty((N, C, D, H, W), dtype=np.float32)
                tin = N * C * D * H * W
                nk.launch("pool", _PREFIX + "avgpool3d_bwd",
                          (max(1, (tin + 255) // 256), 1, 1), (256, 1, 1),
                          [rt._ptr(g), rt._ptr(dx)] + geom)
                _acc(grads, x, dx)
            out_t._backward = bw
        return out_t
    argb = rt.empty(out_shape, dtype=np.int32)
    geom = [_c_int(N), _c_int(C), _c_int(D), _c_int(H), _c_int(W),
            _c_int(od), _c_int(oh), _c_int(ow),
            _c_int(kd), _c_int(kh), _c_int(kw), _c_int(sd), _c_int(sh), _c_int(sw),
            _c_int(pd), _c_int(ph), _c_int(pw)]
    total = N * C * od * oh * ow
    grid = (max(1, (total + 255) // 256), 1, 1)
    if not nk.launch("pool", _PREFIX + "maxpool3d_fwd", grid, (256, 1, 1),
                     [rt._ptr(xi), rt._ptr(yb), rt._ptr(argb)] + geom):
        return None
    out_t = Tensor._from_gpu(yb, requires_grad=need, _parents=(x,) if need else ())
    if need:
        def bw(g, grads):
            dx = rt.empty((N, C, D, H, W), dtype=np.float32)
            tin = N * C * D * H * W
            nk.launch("pool", _PREFIX + "maxpool3d_bwd",
                      (max(1, (tin + 255) // 256), 1, 1), (256, 1, 1),
                      [rt._ptr(g), rt._ptr(argb), rt._ptr(dx)] + geom)
            _acc(grads, x, dx)
        out_t._backward = bw
    return out_t


def _triple3(v):
    if isinstance(v, (tuple, list)):
        return int(v[0]), int(v[1]), int(v[2])
    return int(v), int(v), int(v)


def adaptive_pool2d(x, out_h, out_w, mode):
    """adaptive avg/max pool2d 原生内核。x: CUDA [N,C,H,W]。返回 Tensor 或 None。"""
    x = _as_tensor(x)
    if not _is_cuda(x) or not native_ready() or len(tuple(x.shape)) != 4:
        return None
    if mode not in ("avg", "max"):
        return None
    N, C, H, W = (int(s) for s in x.shape)
    OH, OW = int(out_h), int(out_w)
    if OH <= 0 or OW <= 0:
        return None
    _init_groups()
    rt, nk = _get_nk()
    xi = x._gpu
    out_shape = (N, C, OH, OW)
    yb = rt.empty(out_shape, dtype=np.float32)
    need = bool(x.requires_grad)
    geom = [_c_int(N), _c_int(C), _c_int(H), _c_int(W), _c_int(OH), _c_int(OW)]
    total = N * C * OH * OW
    grid = (max(1, (total + 255) // 256), 1, 1)
    if mode == "avg":
        if not nk.launch("pool", _PREFIX + "adaptavg2d_fwd", grid, (256, 1, 1),
                         [rt._ptr(xi), rt._ptr(yb)] + geom):
            return None
        out_t = Tensor._from_gpu(yb, requires_grad=need, _parents=(x,) if need else ())
        if need:
            def bw(g, grads):
                dx = rt.empty((N, C, H, W), dtype=np.float32)
                tin = N * C * H * W
                nk.launch("pool", _PREFIX + "adaptavg2d_bwd",
                          (max(1, (tin + 255) // 256), 1, 1), (256, 1, 1),
                          [rt._ptr(g), rt._ptr(dx)] + geom)
                _acc(grads, x, dx)
            out_t._backward = bw
        return out_t
    argb = rt.empty(out_shape, dtype=np.int32)
    if not nk.launch("pool", _PREFIX + "adaptmax2d_fwd", grid, (256, 1, 1),
                     [rt._ptr(xi), rt._ptr(yb), rt._ptr(argb)] + geom):
        return None
    out_t = Tensor._from_gpu(yb, requires_grad=need, _parents=(x,) if need else ())
    if need:
        def bw(g, grads):
            dx = rt.empty((N, C, H, W), dtype=np.float32)
            tin = N * C * H * W
            nk.launch("pool", _PREFIX + "adaptmax2d_bwd",
                      (max(1, (tin + 255) // 256), 1, 1), (256, 1, 1),
                      [rt._ptr(g), rt._ptr(argb), rt._ptr(dx)] + geom)
            _acc(grads, x, dx)
        out_t._backward = bw
    return out_t


def adaptive_pool3d(x, out_d, out_h, out_w, mode):
    """adaptive avg/max pool3d 原生内核。x: CUDA [N,C,D,H,W]。返回 Tensor 或 None。"""
    x = _as_tensor(x)
    if not _is_cuda(x) or not native_ready() or len(tuple(x.shape)) != 5:
        return None
    if mode not in ("avg", "max"):
        return None
    N, C, D, H, W = (int(s) for s in x.shape)
    OD, OH, OW = int(out_d), int(out_h), int(out_w)
    if OD <= 0 or OH <= 0 or OW <= 0:
        return None
    _init_groups()
    rt, nk = _get_nk()
    xi = x._gpu
    out_shape = (N, C, OD, OH, OW)
    yb = rt.empty(out_shape, dtype=np.float32)
    need = bool(x.requires_grad)
    geom = [_c_int(N), _c_int(C), _c_int(D), _c_int(H), _c_int(W),
            _c_int(OD), _c_int(OH), _c_int(OW)]
    total = N * C * OD * OH * OW
    grid = (max(1, (total + 255) // 256), 1, 1)
    if mode == "avg":
        if not nk.launch("pool", _PREFIX + "adaptavg3d_fwd", grid, (256, 1, 1),
                         [rt._ptr(xi), rt._ptr(yb)] + geom):
            return None
        out_t = Tensor._from_gpu(yb, requires_grad=need, _parents=(x,) if need else ())
        if need:
            def bw(g, grads):
                dx = rt.empty((N, C, D, H, W), dtype=np.float32)
                tin = N * C * D * H * W
                nk.launch("pool", _PREFIX + "adaptavg3d_bwd",
                          (max(1, (tin + 255) // 256), 1, 1), (256, 1, 1),
                          [rt._ptr(g), rt._ptr(dx)] + geom)
                _acc(grads, x, dx)
            out_t._backward = bw
        return out_t
    argb = rt.empty(out_shape, dtype=np.int32)
    if not nk.launch("pool", _PREFIX + "adaptmax3d_fwd", grid, (256, 1, 1),
                     [rt._ptr(xi), rt._ptr(yb), rt._ptr(argb)] + geom):
        return None
    out_t = Tensor._from_gpu(yb, requires_grad=need, _parents=(x,) if need else ())
    if need:
        def bw(g, grads):
            dx = rt.empty((N, C, D, H, W), dtype=np.float32)
            tin = N * C * D * H * W
            nk.launch("pool", _PREFIX + "adaptmax3d_bwd",
                      (max(1, (tin + 255) // 256), 1, 1), (256, 1, 1),
                      [rt._ptr(g), rt._ptr(argb), rt._ptr(dx)] + geom)
            _acc(grads, x, dx)
        out_t._backward = bw
    return out_t


def extreme(x, dim=None, keepdim=False, is_max=True):
    """原生 amax/amin 归约（CUDA f32 连续）。返回 Tensor 或 None（回退）。"""
    x = _as_tensor(x)
    if not _is_cuda(x) or not native_ready():
        return None
    _init_groups()
    rt, nk = _get_nk()
    shape = tuple(int(s) for s in x.shape)
    if len(shape) == 0:
        return None
    xb = x._gpu
    if getattr(xb, "dtype", None) != np.float32:
        return None
    ndim = len(shape)
    d = None if dim is None else (int(dim) % ndim)
    need = bool(x.requires_grad)
    if d is None or d == ndim - 1:
        if d is None:
            n = int(xb.n)
            if n <= 0:
                return None
            if n >= 32768:
                # R237: 两段式（多 block 局部极致 → 最终归约）；并列取最小全局下标
                nblocks = min(256, max(1, (n + 4095) // 4096))
                pval = rt.empty((nblocks,), dtype=np.float32)
                pidx = rt.empty((nblocks,), dtype=np.int32)
                imax = 1 if is_max else 0
                if not nk.launch("reduce", _PREFIX + "global_extreme_part",
                                 (nblocks, 1, 1), (256, 1, 1),
                                 [rt._ptr(xb), rt._ptr(pval), rt._ptr(pidx),
                                  _c_int(n), _c_int(nblocks), _c_int(imax)]):
                    return None
                outb = rt.empty((1,), dtype=np.float32)
                oidx = rt.empty((1,), dtype=np.int32)
                if not nk.launch("reduce", _PREFIX + "global_extreme_final",
                                 (1, 1, 1), (256, 1, 1),
                                 [rt._ptr(pval), rt._ptr(pidx), rt._ptr(outb),
                                  rt._ptr(oidx), _c_int(nblocks), _c_int(imax)]):
                    return None
                out_shape = tuple(1 for _ in shape) if keepdim else ()
                valb = rt.reshape(outb, out_shape)
                out_t = Tensor._from_gpu(valb, requires_grad=need,
                                         _parents=(x,) if need else ())
                if need:
                    def bw(g, grads):
                        gflat = rt.reshape(g, (1,))
                        dx = rt.empty(shape, dtype=np.float32)
                        nk.launch("reduce", _PREFIX + "global_extreme_bwd",
                                  (max(1, (n + 255) // 256), 1, 1), (256, 1, 1),
                                  [rt._ptr(gflat), rt._ptr(oidx), rt._ptr(dx), _c_int(n)])
                        _acc(grads, x, dx)
                    out_t._backward = bw
                return out_t
            rows, k = 1, n
            xbuf = rt.reshape(xb, (n,))
        else:
            k = shape[-1]
            rows = int(xb.n) // k if k > 0 else 0
            if rows <= 0 or k <= 0:
                return None
            xbuf = xb
        val = rt.empty((rows,), dtype=np.float32)
        idx = rt.empty((rows,), dtype=np.float32)
        if is_max:
            val, idx = rt.rowwise_max(xbuf)
        else:
            if not nk.launch("reduce", _PREFIX + "rowwise_min", (rows, 1, 1), (256, 1, 1),
                             [rt._ptr(xbuf), rt._ptr(val), rt._ptr(idx),
                              _c_int(rows), _c_int(k)]):
                return None
        if d is None:
            out_shape = tuple(1 for _ in shape) if keepdim else ()
        else:
            out_shape = shape[:-1] + ((1,) if keepdim else ())
        valb = rt.reshape(val, out_shape)
        out_t = Tensor._from_gpu(valb, requires_grad=need, _parents=(x,) if need else ())
        if need:
            def bw(g, grads):
                gflat = rt.reshape(g, (rows,))
                if d is None:
                    flat_shape = (k,)
                else:
                    flat_shape = shape
                if is_max:
                    dx = rt.rowwise_max_bwd(gflat, idx, flat_shape)
                else:
                    dx = rt.empty(flat_shape, dtype=np.float32)
                    nk.launch("reduce", _PREFIX + "rowwise_min_bwd", (rows, 1, 1), (256, 1, 1),
                              [rt._ptr(gflat), rt._ptr(idx), rt._ptr(dx),
                               _c_int(rows), _c_int(k)])
                if d is None:
                    dx = rt.reshape(dx, shape)
                _acc(grads, x, dx)
            out_t._backward = bw
        return out_t
    # 任意非末维：x 视为 [outer, R, inner]
    outer = 1
    for s in shape[:d]:
        outer *= s
    R = shape[d]
    inner = 1
    for s in shape[d + 1:]:
        inner *= s
    if outer <= 0 or R <= 0 or inner <= 0:
        return None
    out_n = outer * inner
    out_shape = shape[:d] + ((1,) if keepdim else ()) + shape[d + 1:]
    outb = rt.empty((out_n,), dtype=np.float32)
    idxb = rt.empty((out_n,), dtype=np.int32)
    grid = (max(1, (out_n + 255) // 256), 1, 1)
    if not nk.launch("reduce", _PREFIX + "axis_extreme_fwd", grid, (256, 1, 1),
                     [rt._ptr(xb), rt._ptr(outb), rt._ptr(idxb),
                      _c_int(outer), _c_int(R), _c_int(inner),
                      _c_int(1 if is_max else 0)]):
        return None
    valb = rt.reshape(outb, out_shape)
    out_t = Tensor._from_gpu(valb, requires_grad=need, _parents=(x,) if need else ())
    if need:
        def bw(g, grads):
            gflat = rt.reshape(g, (out_n,))
            dx = rt.empty(shape, dtype=np.float32)
            tin = outer * R * inner
            nk.launch("reduce", _PREFIX + "axis_extreme_bwd",
                      (max(1, (tin + 255) // 256), 1, 1), (256, 1, 1),
                      [rt._ptr(gflat), rt._ptr(idxb), rt._ptr(dx),
                       _c_int(outer), _c_int(R), _c_int(inner)])
            _acc(grads, x, dx)
        out_t._backward = bw
    return out_t


def conv2d(x, weight, bias=None, stride=(1, 1), padding=(0, 0), dilation=(1, 1)):
    """原生 conv2d（groups=1）：im2col 设备内核 + cuBLAS matmul + col2im 反向。

    x: CUDA [N,C,H,W]；weight: CUDA [Cout,C,kh,kw]；返回 Tensor 或 None（回退旧 gather 路径）。
    autograd：
      * 对 weight/bias：cols_t @ w2 走 ORV matmul 现有反向（cuBLAS）自动求导；
      * 对 x：cols_t 是一个带自定义 `_backward` 的 Tensor，收到 dcols 后跑原生
        `r233_col2im2d_bwd` 得到 dx 并 `_acc` 回 x。
    """
    x = _as_tensor(x)
    w = _as_tensor(weight)
    if not (_is_cuda(x) and _is_cuda(w)) or not native_ready():
        return None
    if len(tuple(x.shape)) != 4 or len(tuple(w.shape)) != 4:
        return None
    N, C, H, W = (int(s) for s in x.shape)
    Cout, Cg, kh, kw = (int(s) for s in w.shape)
    if Cg != C or Cout <= 0 or kh <= 0 or kw <= 0:
        return None
    sh, sw = (int(stride[0]), int(stride[1])) if isinstance(stride, (tuple, list)) else (int(stride), int(stride))
    ph, pw = (int(padding[0]), int(padding[1])) if isinstance(padding, (tuple, list)) else (int(padding), int(padding))
    dh, dw = (int(dilation[0]), int(dilation[1])) if isinstance(dilation, (tuple, list)) else (int(dilation), int(dilation))
    if sh <= 0 or sw <= 0 or dh <= 0 or dw <= 0:
        return None
    oh = (H + 2 * ph - dh * (kh - 1) - 1) // sh + 1
    ow = (W + 2 * pw - dw * (kw - 1) - 1) // sw + 1
    if oh <= 0 or ow <= 0:
        return None
    _init_groups()
    rt, nk = _get_nk()
    K = C * kh * kw
    P = N * oh * ow
    if P <= 0 or K <= 0:
        return None
    cols = rt.empty((P, K), dtype=np.float32)
    geom = [_c_int(N), _c_int(C), _c_int(H), _c_int(W), _c_int(oh), _c_int(ow),
            _c_int(kh), _c_int(kw), _c_int(sh), _c_int(sw), _c_int(ph), _c_int(pw),
            _c_int(dh), _c_int(dw)]
    total = P * K
    if not nk.launch("conv", _PREFIX + "im2col2d_fwd",
                     (max(1, (total + 255) // 256), 1, 1), (256, 1, 1),
                     [rt._ptr(x._gpu), rt._ptr(cols)] + geom):
        return None
    need_x = bool(x.requires_grad)
    cols_t = Tensor._from_gpu(cols, requires_grad=need_x, _parents=(x,) if need_x else ())
    if need_x:
        def bw_cols(g, grads):
            dx = rt.empty((N, C, H, W), dtype=np.float32)
            tin = N * C * H * W
            nk.launch("conv", _PREFIX + "col2im2d_bwd",
                      (max(1, (tin + 255) // 256), 1, 1), (256, 1, 1),
                      [rt._ptr(g), rt._ptr(dx)] + geom)
            _acc(grads, x, dx)
        cols_t._backward = bw_cols
    w2 = w.reshape(Cout, K).transpose(1, 0)          # [K, Cout]（autograd 链保留）
    y = (cols_t @ w2).reshape(N, oh, ow, Cout).permute(0, 3, 1, 2)
    if bias is not None:
        y = y + _as_tensor(bias).reshape(1, Cout, 1, 1)
    return y


def instance_norm(input, weight=None, bias=None, eps=1e-5):
    """原生 instance_norm（训练统计：每个 (N,C) 平面独立归一化；可选 affine）。

    返回 Tensor 或 None（非 CUDA/原生不可用/权重形状不符时回退 group_norm 组合路径）。
    autograd：自定义 backward 一次给出 dx（行内两遍统计），并给出 dγ/dβ（按行统计后按通道汇总）。
    """
    x = _as_tensor(input)
    if not _is_cuda(x) or not native_ready():
        return None
    shape = tuple(int(s) for s in x.shape)
    if len(shape) < 2:
        return None
    N, C = shape[0], shape[1]
    S = 1
    for s in shape[2:]:
        S *= s
    if N <= 0 or C <= 0 or S <= 0:
        return None
    if getattr(x._gpu, "dtype", None) != np.float32:
        return None
    wt = bt = None
    if weight is not None:
        wt = _as_tensor(weight)
        if (not _is_cuda(wt)) or tuple(int(s) for s in wt.shape) != (C,) or \
                getattr(wt._gpu, "dtype", None) != np.float32:
            return None
    if bias is not None:
        bt = _as_tensor(bias)
        if (not _is_cuda(bt)) or tuple(int(s) for s in bt.shape) != (C,) or \
                getattr(bt._gpu, "dtype", None) != np.float32:
            return None
    _init_groups()
    rt, nk = _get_nk()
    rows = N * C
    xb = x._gpu
    out = rt.empty(shape, dtype=np.float32)
    mean = rt.empty((rows,), dtype=np.float32)
    rstd = rt.empty((rows,), dtype=np.float32)
    has_affine = 1 if (wt is not None or bt is not None) else 0
    wbuf = wt._gpu if wt is not None else rt.h2d(np.ones(C, np.float32))
    bbuf = bt._gpu if bt is not None else rt.h2d(np.zeros(C, np.float32))
    grid = (rows, 1, 1)
    if not nk.launch("norm", _PREFIX + "instancenorm_fwd", grid, (256, 1, 1),
                     [rt._ptr(xb), rt._ptr(out), rt._ptr(mean), rt._ptr(rstd),
                      rt._ptr(wbuf), rt._ptr(bbuf),
                      _c_int(rows), _c_int(S), _c_int(C), _c_float(float(eps)),
                      _c_int(has_affine)]):
        return None
    need = bool(x.requires_grad or
                (wt is not None and wt.requires_grad) or
                (bt is not None and bt.requires_grad))
    parents = []
    if x.requires_grad:
        parents.append(x)
    if wt is not None and wt.requires_grad:
        parents.append(wt)
    if bt is not None and bt.requires_grad:
        parents.append(bt)
    out_t = Tensor._from_gpu(out, requires_grad=need, _parents=tuple(parents) if need else ())
    if need:
        def bw(g, grads):
            dx = rt.empty(shape, dtype=np.float32)
            dw_row = rt.empty((rows,), dtype=np.float32)
            db_row = rt.empty((rows,), dtype=np.float32)
            nk.launch("norm", _PREFIX + "instancenorm_bwd", grid, (256, 1, 1),
                      [rt._ptr(g), rt._ptr(xb), rt._ptr(mean), rt._ptr(rstd), rt._ptr(wbuf),
                       rt._ptr(dx), rt._ptr(dw_row), rt._ptr(db_row),
                       _c_int(rows), _c_int(S), _c_int(C), _c_int(has_affine)])
            if x.requires_grad:
                _acc(grads, x, dx)
            if has_affine and (wt is not None and wt.requires_grad or
                               bt is not None and bt.requires_grad):
                dw = rt.empty((C,), dtype=np.float32)
                db = rt.empty((C,), dtype=np.float32)
                nk.launch("norm", _PREFIX + "instancenorm_affine_bwd",
                          (max(1, (C + 255) // 256), 1, 1), (256, 1, 1),
                          [rt._ptr(dw_row), rt._ptr(db_row), rt._ptr(dw), rt._ptr(db),
                           _c_int(N), _c_int(C)])
                if wt is not None and wt.requires_grad:
                    _acc(grads, wt, dw)
                if bt is not None and bt.requires_grad:
                    _acc(grads, bt, db)
        out_t._backward = bw
    return out_t


def pad(x, padding, mode):
    """原生 reflect/replicate padding（支持 1D / 2D 尾维；更高维或非法参数返回 None 回退）。

    1D 经 H=1 的 2D 内核复用；x 前导维展平为 B。可微（fwd 映射；bwd 输入中心确定性 gather）。
    """
    x = _as_tensor(x)
    if not _is_cuda(x) or not native_ready():
        return None
    if mode not in ("reflect", "replicate"):
        return None
    if getattr(x._gpu, "dtype", None) != np.float32:
        return None
    p = [int(v) for v in padding]
    k = len(p) // 2
    if len(p) % 2 or k not in (1, 2):
        return None
    if any(v < 0 for v in p):
        return None
    shape = tuple(int(s) for s in x.shape)
    nd = len(shape)
    if k > nd:
        return None
    if all(v == 0 for v in p):
        return None
    if k == 1:
        pl, pr = p[0], p[1]
        pt = pb = 0
        B = 1
        for s in shape[:-1]:
            B *= s
        H, W = 1, shape[-1]
        out_shape = shape[:-1] + (W + pl + pr,)
    else:
        pl, pr, pt, pb = p[0], p[1], p[2], p[3]
        B = 1
        for s in shape[:-2]:
            B *= s
        H, W = shape[-2], shape[-1]
        out_shape = shape[:-2] + (H + pt + pb, W + pl + pr)
    if B <= 0 or H <= 0 or W <= 0:
        return None
    if mode == "reflect":
        # 内核为单次反弹公式：要求 pad < 对应输入维（反射填充的 torch 约束）
        if pl >= W or pr >= W:
            return None
        if k == 2 and (pt >= H or pb >= H):
            return None
    OH, OW = H + pt + pb, W + pl + pr
    if OH <= 0 or OW <= 0:
        return None
    _init_groups()
    rt, nk = _get_nk()
    out = rt.empty(out_shape, dtype=np.float32)
    mflag = 0 if mode == "reflect" else 1
    total = B * OH * OW
    if not nk.launch("pad", _PREFIX + "pad2d_fwd",
                     (max(1, (total + 255) // 256), 1, 1), (256, 1, 1),
                     [rt._ptr(x._gpu), rt._ptr(out),
                      _c_int(B), _c_int(H), _c_int(W), _c_int(OH), _c_int(OW),
                      _c_int(pl), _c_int(pt), _c_int(mflag)]):
        return None
    need = bool(x.requires_grad)
    out_t = Tensor._from_gpu(out, requires_grad=need, _parents=(x,) if need else ())
    if need:
        def bw(g, grads):
            dx = rt.empty(shape, dtype=np.float32)
            tin = B * H * W
            nk.launch("pad", _PREFIX + "pad2d_bwd",
                      (max(1, (tin + 255) // 256), 1, 1), (256, 1, 1),
                      [rt._ptr(g), rt._ptr(dx),
                       _c_int(B), _c_int(H), _c_int(W), _c_int(OH), _c_int(OW),
                       _c_int(pl), _c_int(pr), _c_int(pt), _c_int(pb), _c_int(mflag)])
            _acc(grads, x, dx)
        out_t._backward = bw
    return out_t


def unfold(x, dimension, size, step):
    """原生 Tensor.unfold（任意维滑窗）：输出 shape[:d]+(out_len,)+shape[d+1:]+(k,)。

    fwd 映射 gather；bwd 输入中心 gather（确定性、无 atomic）。不支持时返回 None 回退旧实现。
    """
    x = _as_tensor(x)
    if not _is_cuda(x) or not native_ready():
        return None
    if getattr(x._gpu, "dtype", None) != np.float32:
        return None
    shape = tuple(int(s) for s in x.shape)
    nd = len(shape)
    if nd < 1:
        return None
    d = int(dimension)
    if d < 0:
        d += nd
    if d < 0 or d >= nd:
        return None
    L = shape[d]
    k = int(size)
    s = int(step)
    if k <= 0 or s <= 0 or k > L:
        return None
    out_len = (L - k) // s + 1
    if out_len <= 0:
        return None
    outer = 1
    for v in shape[:d]:
        outer *= v
    inner = 1
    for v in shape[d + 1:]:
        inner *= v
    if outer <= 0 or inner <= 0:
        return None
    out_shape = shape[:d] + (out_len,) + shape[d + 1:] + (k,)
    _init_groups()
    rt, nk = _get_nk()
    out = rt.empty(out_shape, dtype=np.float32)
    total = outer * out_len * inner * k
    if not nk.launch("window", _PREFIX + "unfold_fwd",
                     (max(1, (total + 255) // 256), 1, 1), (256, 1, 1),
                     [rt._ptr(x._gpu), rt._ptr(out),
                      _c_int(outer), _c_int(L), _c_int(inner),
                      _c_int(out_len), _c_int(k), _c_int(s)]):
        return None
    need = bool(x.requires_grad)
    out_t = Tensor._from_gpu(out, requires_grad=need, _parents=(x,) if need else ())
    if need:
        def bw(g, grads):
            dx = rt.empty(shape, dtype=np.float32)
            tin = outer * L * inner
            nk.launch("window", _PREFIX + "unfold_bwd",
                      (max(1, (tin + 255) // 256), 1, 1), (256, 1, 1),
                      [rt._ptr(g), rt._ptr(dx),
                       _c_int(outer), _c_int(L), _c_int(inner),
                       _c_int(out_len), _c_int(k), _c_int(s)])
            _acc(grads, x, dx)
        out_t._backward = bw
    return out_t


def glu(x, dim=-1):
    """原生 glu：沿 dim 对半切 a/b，y = a * sigmoid(b)（任意前导/尾随维）。

    fwd 与 bwd 单次内核（da = g*s, db = g*a*s*(1-s)）；不适用返回 None 回退旧实现。
    """
    x = _as_tensor(x)
    if not _is_cuda(x) or not native_ready():
        return None
    if getattr(x._gpu, "dtype", None) != np.float32:
        return None
    shape = tuple(int(s) for s in x.shape)
    nd = len(shape)
    if nd < 1:
        return None
    d = int(dim)
    if d < 0:
        d += nd
    if d < 0 or d >= nd:
        return None
    D = shape[d]
    if D <= 0 or D % 2:
        return None
    half = D // 2
    outer = 1
    for v in shape[:d]:
        outer *= v
    inner = 1
    for v in shape[d + 1:]:
        inner *= v
    if outer <= 0 or inner <= 0:
        return None
    out_shape = shape[:d] + (half,) + shape[d + 1:]
    _init_groups()
    rt, nk = _get_nk()
    out = rt.empty(out_shape, dtype=np.float32)
    total = outer * half * inner
    if not nk.launch("window", _PREFIX + "glu_fwd",
                     (max(1, (total + 255) // 256), 1, 1), (256, 1, 1),
                     [rt._ptr(x._gpu), rt._ptr(out),
                      _c_int(outer), _c_int(half), _c_int(inner)]):
        return None
    need = bool(x.requires_grad)
    out_t = Tensor._from_gpu(out, requires_grad=need, _parents=(x,) if need else ())
    if need:
        def bw(g, grads):
            dx = rt.empty(shape, dtype=np.float32)
            nk.launch("window", _PREFIX + "glu_bwd",
                      (max(1, (total + 255) // 256), 1, 1), (256, 1, 1),
                      [rt._ptr(x._gpu), rt._ptr(g), rt._ptr(dx),
                       _c_int(outer), _c_int(half), _c_int(inner)])
            _acc(grads, x, dx)
        out_t._backward = bw
    return out_t


def overlap_add(frames, hop):
    """原生 overlap-add（istft 用）：frames CUDA f32 [B,T,K] → out [B,(T-1)*hop+K]。

    替代 `audio_ops._overlap_add` 的多次 pad+add 编排；反向确定性 gather（无 atomic）。
    不适用返回 None 回退旧实现。
    """
    frames = _as_tensor(frames)
    if not _is_cuda(frames) or not native_ready():
        return None
    if getattr(frames._gpu, "dtype", None) != np.float32:
        return None
    shape = tuple(int(s) for s in frames.shape)
    if len(shape) != 3:
        return None
    B, Tn, K = shape
    hop = int(hop)
    if B <= 0 or Tn <= 0 or K <= 0 or hop <= 0:
        return None
    Lout = (Tn - 1) * hop + K
    if Lout <= 0:
        return None
    _init_groups()
    rt, nk = _get_nk()
    out = rt.empty((B, Lout), dtype=np.float32)
    geom = [_c_int(B), _c_int(Tn), _c_int(K), _c_int(hop), _c_int(Lout)]
    if not nk.launch("window", _PREFIX + "overlap_add_fwd",
                     (max(1, (B * Lout + 255) // 256), 1, 1), (256, 1, 1),
                     [rt._ptr(frames._gpu), rt._ptr(out)] + geom):
        return None
    need = bool(frames.requires_grad)
    out_t = Tensor._from_gpu(out, requires_grad=need,
                             _parents=(frames,) if need else ())
    if need:
        def bw(g, grads):
            dframes = rt.empty((B, Tn, K), dtype=np.float32)
            tin = B * Tn * K
            nk.launch("window", _PREFIX + "overlap_add_bwd",
                      (max(1, (tin + 255) // 256), 1, 1), (256, 1, 1),
                      [rt._ptr(g), rt._ptr(dframes)] + geom)
            _acc(grads, frames, dframes)
        out_t._backward = bw
    return out_t


def bicubic2d(x, out_h, out_w, scale_h, scale_w, align_corners):
    """原生 bicubic 2D 插值（4D NCHW，PyTorch 语义 A=-0.75，可分离两趟）。

    scale_h/scale_w 与 interp.py 的尺度定义一致（align_corners=True: (in-1)/(out-1)；
    否则 1/scale_factor 或 in/out）。前向 H/V 两趟；反向输入中心确定性 gather（无 atomic）。
    返回 Tensor 或 None（不适用/原生不可用时回退旧组合实现）。
    """
    x = _as_tensor(x)
    if not _is_cuda(x) or not native_ready():
        return None
    if getattr(x._gpu, "dtype", None) != np.float32:
        return None
    shape = tuple(int(s) for s in x.shape)
    if len(shape) != 4:
        return None
    N, C, H, W = shape
    OH, OW = int(out_h), int(out_w)
    if N <= 0 or C <= 0 or H <= 0 or W <= 0 or OH <= 0 or OW <= 0:
        return None
    NC = N * C
    ac = 1 if align_corners else 0
    _init_groups()
    rt, nk = _get_nk()
    taps_h = rt.empty((4 * OH,), dtype=np.float32)
    wts_h = rt.empty((4 * OH,), dtype=np.float32)
    taps_w = rt.empty((4 * OW,), dtype=np.float32)
    wts_w = rt.empty((4 * OW,), dtype=np.float32)
    if not nk.launch("resample", _PREFIX + "bicubic_axis",
                     (max(1, (OH + 255) // 256), 1, 1), (256, 1, 1),
                     [rt._ptr(taps_h), rt._ptr(wts_h), _c_int(H), _c_int(OH),
                      _c_float(float(scale_h)), _c_int(ac)]):
        return None
    if not nk.launch("resample", _PREFIX + "bicubic_axis",
                     (max(1, (OW + 255) // 256), 1, 1), (256, 1, 1),
                     [rt._ptr(taps_w), rt._ptr(wts_w), _c_int(W), _c_int(OW),
                      _c_float(float(scale_w)), _c_int(ac)]):
        return None
    tmp = rt.empty((NC, H, OW), dtype=np.float32)
    total_h = NC * H * OW
    if not nk.launch("resample", _PREFIX + "bicubic_h_fwd",
                     (max(1, (total_h + 255) // 256), 1, 1), (256, 1, 1),
                     [rt._ptr(x._gpu), rt._ptr(taps_w), rt._ptr(wts_w), rt._ptr(tmp),
                      _c_int(NC), _c_int(H), _c_int(W), _c_int(OW)]):
        return None
    out = rt.empty((N, C, OH, OW), dtype=np.float32)
    total = NC * OH * OW
    if not nk.launch("resample", _PREFIX + "bicubic_v_fwd",
                     (max(1, (total + 255) // 256), 1, 1), (256, 1, 1),
                     [rt._ptr(tmp), rt._ptr(taps_h), rt._ptr(wts_h), rt._ptr(out),
                      _c_int(NC), _c_int(H), _c_int(OW), _c_int(OH)]):
        return None
    need = bool(x.requires_grad)
    out_t = Tensor._from_gpu(out, requires_grad=need, _parents=(x,) if need else ())
    if need:
        def bw(g, grads):
            dtmp = rt.empty((NC, H, OW), dtype=np.float32)
            dx = rt.empty((N, C, H, W), dtype=np.float32)
            nk.launch("resample", _PREFIX + "bicubic_v_bwd",
                      (max(1, (total_h + 255) // 256), 1, 1), (256, 1, 1),
                      [rt._ptr(g), rt._ptr(taps_h), rt._ptr(wts_h), rt._ptr(dtmp),
                       _c_int(NC), _c_int(H), _c_int(OW), _c_int(OH),
                       _c_float(float(scale_h)), _c_int(ac)])
            nk.launch("resample", _PREFIX + "bicubic_h_bwd",
                      (max(1, (NC * H * W + 255) // 256), 1, 1), (256, 1, 1),
                      [rt._ptr(dtmp), rt._ptr(taps_w), rt._ptr(wts_w), rt._ptr(dx),
                       _c_int(NC), _c_int(H), _c_int(W), _c_int(OW),
                       _c_float(float(scale_w)), _c_int(ac)])
            _acc(grads, x, dx)
        out_t._backward = bw
    return out_t


def conv_transpose1d(x, weight, bias=None, stride=1, padding=0, output_padding=0,
                     groups=1, dilation=1):
    """原生 conv_transpose1d（fwd / dx / dw / db 四个内核，支持 stride/padding/
    output_padding/dilation/groups）。

    x [N,Cin,L]；weight [Cin,Cout/g,K]；bias [Cout] 或 None。返回 Tensor 或 None
    （不适用/原生不可用时回退旧编排）。反向全部确定性累加、无 atomic。
    """
    x = _as_tensor(x)
    w = _as_tensor(weight)
    if not (_is_cuda(x) and _is_cuda(w)) or not native_ready():
        return None
    if getattr(x._gpu, "dtype", None) != np.float32 or \
            getattr(w._gpu, "dtype", None) != np.float32:
        return None
    if len(tuple(x.shape)) != 3 or len(tuple(w.shape)) != 3:
        return None
    N, Cin, L = (int(v) for v in x.shape)
    Cin_w, Cout_g, K = (int(v) for v in w.shape)
    g = int(groups)
    if g <= 0 or Cin % g or Cin_w != Cin or Cout_g <= 0 or K <= 0:
        return None
    if N <= 0 or L <= 0:
        return None
    Cin_g = Cin // g
    Cout = Cout_g * g
    s, p, op, d = int(stride), int(padding), int(output_padding), int(dilation)
    if s <= 0 or d <= 0 or op < 0 or op >= max(s, d):
        return None
    Lout = (L - 1) * s - 2 * p + d * (K - 1) + op + 1
    if Lout <= 0:
        return None
    bt = None
    if bias is not None:
        bt = _as_tensor(bias)
        if (not _is_cuda(bt)) or getattr(bt._gpu, "dtype", None) != np.float32 or \
                tuple(int(v) for v in bt.shape) != (Cout,):
            return None
    _init_groups()
    rt, nk = _get_nk()
    out = rt.empty((N, Cout, Lout), dtype=np.float32)
    has_bias = 1 if bt is not None else 0
    bias_ptr = rt._ptr(bt._gpu) if bt is not None else rt._ptr(rt.empty((1,), dtype=np.float32))
    total = N * Cout * Lout
    geom = [_c_int(N), _c_int(Cin_g), _c_int(g), _c_int(L), _c_int(Cout_g),
            _c_int(K), _c_int(Lout), _c_int(s), _c_int(p), _c_int(d)]
    if not nk.launch("conv", _PREFIX + "ct1d_fwd",
                     (max(1, (total + 255) // 256), 1, 1), (256, 1, 1),
                     [rt._ptr(x._gpu), rt._ptr(w._gpu), bias_ptr, rt._ptr(out)]
                     + geom + [_c_int(has_bias)]):
        return None
    need = bool(x.requires_grad or w.requires_grad or
                (bt is not None and bt.requires_grad))
    parents = []
    if x.requires_grad:
        parents.append(x)
    if w.requires_grad:
        parents.append(w)
    if bt is not None and bt.requires_grad:
        parents.append(bt)
    out_t = Tensor._from_gpu(out, requires_grad=need, _parents=tuple(parents) if need else ())
    if need:
        def bw(gg, grads):
            if x.requires_grad:
                dx = rt.empty((N, Cin, L), dtype=np.float32)
                tin = N * Cin * L
                nk.launch("conv", _PREFIX + "ct1d_dx",
                          (max(1, (tin + 255) // 256), 1, 1), (256, 1, 1),
                          [rt._ptr(gg), rt._ptr(w._gpu), rt._ptr(dx)] + geom)
                _acc(grads, x, dx)
            if w.requires_grad:
                dw = rt.empty((Cin, Cout_g, K), dtype=np.float32)
                tw = Cin * Cout_g * K
                nk.launch("conv", _PREFIX + "ct1d_dw",
                          (max(1, (tw + 255) // 256), 1, 1), (256, 1, 1),
                          [rt._ptr(x._gpu), rt._ptr(gg), rt._ptr(dw)] + geom)
                _acc(grads, w, dw)
            if bt is not None and bt.requires_grad:
                db = rt.empty((Cout,), dtype=np.float32)
                nk.launch("conv", _PREFIX + "ct1d_db",
                          (max(1, (Cout + 255) // 256), 1, 1), (256, 1, 1),
                          [rt._ptr(gg), rt._ptr(db), _c_int(N), _c_int(Cout), _c_int(Lout)])
                _acc(grads, bt, db)
        out_t._backward = bw
    return out_t


def _fft_power2_ok(n):
    return 1 < int(n) <= 4096 and (int(n) & (int(n) - 1)) == 0


def fft_real(x2d, onesided, scale):
    """原生 radix-2 FFT（实数输入）：2D 连续 CUDA f32 [M,N] → 打包 [M,F,2]。

    onesided=True → F=N//2+1（rfft）；False → F=N（fft 双侧）。前向乘 scale；
    反向为伴随（IFFT_unscaled(零填充梯度) 实部 × scale）。N 须为 2 的幂且 ≤4096。
    返回 Tensor 或 None（不适用回退旧 DFT 基 matmul 实现）。
    """
    x2d = _as_tensor(x2d)
    if not _is_cuda(x2d) or not native_ready():
        return None
    if getattr(x2d._gpu, "dtype", None) != np.float32:
        return None
    shape = tuple(int(s) for s in x2d.shape)
    if len(shape) != 2:
        return None
    M, N = shape
    if M <= 0 or not _fft_power2_ok(N):
        return None
    F = N // 2 + 1 if onesided else N
    _init_groups()
    rt, nk = _get_nk()
    out = rt.empty((M, F, 2), dtype=np.float32)
    xi = x2d._gpu
    shared = 8 * N
    block = (min(256, max(32, N // 2)), 1, 1)
    grid = (M, 1, 1)
    if not nk.launch("fft", _PREFIX + "fft_fwd", grid, block,
                     [rt._ptr(xi), rt._ptr(xi), rt._ptr(out),
                      _c_int(M), _c_int(N), _c_int(1 if onesided else 0),
                      _c_float(float(scale)), _c_int(0)], shared=shared):
        return None
    need = bool(x2d.requires_grad)
    out_t = Tensor._from_gpu(out, requires_grad=need, _parents=(x2d,) if need else ())
    if need:
        def bw(g, grads):
            dx = rt.empty((M, N), dtype=np.float32)
            nk.launch("fft", _PREFIX + "fft_adjoint", grid, block,
                      [rt._ptr(g), rt._ptr(dx), _c_int(M), _c_int(N),
                       _c_int(F), _c_float(float(scale)), _c_int(0)], shared=shared)
            _acc(grads, x2d, dx)
        out_t._backward = bw
    return out_t


def ifft_packed(packed2d, n, onesided, base_scale):
    """原生 radix-2 逆 FFT：打包 [M,F,2] → 实数 [M,N]。

    onesided=True（irfft）：F=N//2+1，Hermitian 扩展到 N 点；False（ifft）：F=N。
    前向 = Re(IFFT_unscaled)*base；反向 = FFT_unscaled(g) 前 F 项 × base×s_k
    （s_k：DC 与偶数 N 的 Nyquist 为 1，其余 2；full 模式全部 1）。
    """
    packed2d = _as_tensor(packed2d)
    if not _is_cuda(packed2d) or not native_ready():
        return None
    if getattr(packed2d._gpu, "dtype", None) != np.float32:
        return None
    shape = tuple(int(s) for s in packed2d.shape)
    if len(shape) != 3 or shape[2] != 2:
        return None
    M, F_in, _ = shape
    N = int(n)
    if M <= 0 or not _fft_power2_ok(N):
        return None
    want = (N // 2 + 1) if onesided else N
    if F_in != want:
        return None
    _init_groups()
    rt, nk = _get_nk()
    out = rt.empty((M, N), dtype=np.float32)
    xi = packed2d._gpu
    shared = 8 * N
    block = (min(256, max(32, N // 2)), 1, 1)
    grid = (M, 1, 1)
    if not nk.launch("fft", _PREFIX + "ifft_fwd", grid, block,
                     [rt._ptr(xi), rt._ptr(out), _c_int(M), _c_int(N),
                      _c_int(F_in), _c_int(1 if onesided else 0),
                      _c_float(float(base_scale))], shared=shared):
        return None
    need = bool(packed2d.requires_grad)
    out_t = Tensor._from_gpu(out, requires_grad=need,
                             _parents=(packed2d,) if need else ())
    if need:
        def bw(g, grads):
            dp = rt.empty((M, F_in, 2), dtype=np.float32)
            nk.launch("fft", _PREFIX + "ifft_adjoint", grid, block,
                      [rt._ptr(g), rt._ptr(dp), _c_int(M), _c_int(N),
                       _c_int(F_in), _c_int(1 if onesided else 0),
                       _c_float(float(base_scale))], shared=shared)
            _acc(grads, packed2d, dp)
        out_t._backward = bw
    return out_t


def spectrum_power(spec, is_mag):
    """原生 STFT 功率/幅值后处理：打包频谱 [...,F,T,2] → [...,F,T]。

    is_mag=True → sqrt(re²+im²)；False → re²+im²。反向单内核（幅值 0 处梯度置 0）。
    返回 Tensor 或 None（不适用回退组合实现）。
    """
    spec = _as_tensor(spec)
    if not _is_cuda(spec) or not native_ready():
        return None
    if getattr(spec._gpu, "dtype", None) != np.float32:
        return None
    shape = tuple(int(s) for s in spec.shape)
    if len(shape) < 3 or shape[-1] != 2:
        return None
    n = int(spec._gpu.n) // 2
    if n <= 0:
        return None
    out_shape = shape[:-1]
    _init_groups()
    rt, nk = _get_nk()
    out = rt.empty(out_shape, dtype=np.float32)
    grid = (max(1, (n + 255) // 256), 1, 1)
    flag = 1 if is_mag else 0
    if not nk.launch("fft", _PREFIX + "spec_power_fwd", grid, (256, 1, 1),
                     [rt._ptr(spec._gpu), rt._ptr(out), _c_int(n), _c_int(flag)]):
        return None
    need = bool(spec.requires_grad)
    out_t = Tensor._from_gpu(out, requires_grad=need, _parents=(spec,) if need else ())
    if need:
        def bw(g, grads):
            ds = rt.empty(shape, dtype=np.float32)
            nk.launch("fft", _PREFIX + "spec_power_bwd", grid, (256, 1, 1),
                      [rt._ptr(spec._gpu), rt._ptr(g), rt._ptr(ds),
                       _c_int(n), _c_int(flag)])
            _acc(grads, spec, ds)
        out_t._backward = bw
    return out_t


def mel_project(spec, fb):
    """原生 Mel 滤波器组投影：spec CUDA f32 [B,F,T] × fb [F,M] → [B,M,T]。

    fb 视为常量（与 mel_spectrogram 语义一致）；若 fb 需要梯度则返回 None 回退 matmul。
    """
    spec = _as_tensor(spec)
    fb = _as_tensor(fb)
    if not (_is_cuda(spec) and _is_cuda(fb)) or not native_ready():
        return None
    if getattr(spec._gpu, "dtype", None) != np.float32 or \
            getattr(fb._gpu, "dtype", None) != np.float32:
        return None
    if getattr(fb, "requires_grad", False):
        return None
    shape = tuple(int(s) for s in spec.shape)
    fshape = tuple(int(s) for s in fb.shape)
    if len(shape) != 3 or len(fshape) != 2:
        return None
    B, F, Tn = shape
    if fshape[0] != F or B <= 0 or F <= 0 or Tn <= 0 or fshape[1] <= 0:
        return None
    M = fshape[1]
    _init_groups()
    rt, nk = _get_nk()
    out = rt.empty((B, M, Tn), dtype=np.float32)
    total = B * M * Tn
    grid = (max(1, (total + 255) // 256), 1, 1)
    geom = [_c_int(B), _c_int(F), _c_int(Tn), _c_int(M)]
    if not nk.launch("audio", _PREFIX + "mel_fwd", grid, (256, 1, 1),
                     [rt._ptr(spec._gpu), rt._ptr(fb._gpu), rt._ptr(out)] + geom):
        return None
    need = bool(spec.requires_grad)
    out_t = Tensor._from_gpu(out, requires_grad=need, _parents=(spec,) if need else ())
    if need:
        def bw(g, grads):
            ds = rt.empty((B, F, Tn), dtype=np.float32)
            tin = B * F * Tn
            nk.launch("audio", _PREFIX + "mel_bwd",
                      (max(1, (tin + 255) // 256), 1, 1), (256, 1, 1),
                      [rt._ptr(g), rt._ptr(fb._gpu), rt._ptr(ds)] + geom)
            _acc(grads, spec, ds)
        out_t._backward = bw
    return out_t


_STFT_PAD_MODES = {"constant": 0, "reflect": 1, "replicate": 2, "circular": 3}


def stft_forward(x2d, window, n_fft, hop, pad, pad_mode, onesided, scale):
    """融合原生 STFT：x2d CUDA f32 [B,L] × window [N] → 打包频谱 [B,F,T,2]。

    单内核完成 pad 映射（constant/reflect/replicate/circular）+ 分帧 + 加窗 + 正 FFT +
    [B,F,T,2] 输出布局；反向两内核：帧级伴随逆变换（× scale × window）→ 输入中心
    确定性 gather（pad/分帧伴随，无 atomic）。N 须为 2 的幂 ≤4096。
    返回 Tensor 或 None（不适用回退旧组合链路）。
    """
    x2d = _as_tensor(x2d)
    window = _as_tensor(window)
    if not (_is_cuda(x2d) and _is_cuda(window)) or not native_ready():
        return None
    if getattr(x2d._gpu, "dtype", None) != np.float32 or \
            getattr(window._gpu, "dtype", None) != np.float32:
        return None
    shape = tuple(int(s) for s in x2d.shape)
    wshape = tuple(int(s) for s in window.shape)
    if len(shape) != 2 or len(wshape) != 1:
        return None
    B, L = shape
    N = int(n_fft)
    hop = int(hop)
    pad = int(pad)
    if B <= 0 or L <= 0 or wshape[0] != N or hop <= 0 or pad < 0:
        return None
    if not _fft_power2_ok(N):
        return None
    mode = _STFT_PAD_MODES.get(str(pad_mode))
    if mode is None:
        return None
    if mode == 1 and L > 1 and pad >= L:
        return None  # 反射填充要求 pad < L；交给旧路径抛同样的 ValueError
    Lp = L + 2 * pad
    if Lp < N:
        return None
    Tn = (Lp - N) // hop + 1
    if Tn <= 0:
        return None
    F = (N // 2 + 1) if onesided else N
    _init_groups()
    rt, nk = _get_nk()
    out = rt.empty((B, F, Tn, 2), dtype=np.float32)
    shared = 8 * N
    block = (min(256, max(32, N // 2)), 1, 1)
    grid = (B * Tn, 1, 1)
    geom = [_c_int(B), _c_int(L), _c_int(N), _c_int(hop), _c_int(Tn),
            _c_int(F), _c_int(pad), _c_int(mode), _c_float(float(scale))]
    if not nk.launch("fft", _PREFIX + "stft_fwd", grid, block,
                     [rt._ptr(x2d._gpu), rt._ptr(window._gpu), rt._ptr(out)] + geom,
                     shared=shared):
        return None
    need = bool(x2d.requires_grad)
    out_t = Tensor._from_gpu(out, requires_grad=need, _parents=(x2d,) if need else ())
    if need:
        def bw(g, grads):
            dtw = rt.empty((B, Tn, N), dtype=np.float32)
            nk.launch("fft", _PREFIX + "stft_bwd_frames", grid, block,
                      [rt._ptr(g), rt._ptr(window._gpu), rt._ptr(dtw),
                       _c_int(B), _c_int(Tn), _c_int(N), _c_int(F),
                       _c_float(float(scale))], shared=shared)
            dx = rt.empty((B, L), dtype=np.float32)
            tin = B * L
            nk.launch("fft", _PREFIX + "stft_bwd_dx",
                      (max(1, (tin + 255) // 256), 1, 1), (256, 1, 1),
                      [rt._ptr(dtw), rt._ptr(dx), _c_int(B), _c_int(L), _c_int(N),
                       _c_int(hop), _c_int(Tn), _c_int(pad), _c_int(mode)])
            _acc(grads, x2d, dx)
        out_t._backward = bw
    return out_t


def slice_axis_fwd(xbuf, O, D, I, start, R):
    """低层原生单轴切片 gather：x [O,D,I] 取第 1 维 [start,start+R) → [O,R,I] GpuBuf。

    不适用/原生不可用返回 None（调用方回退通用 index_gather）。
    """
    if not native_ready() or getattr(xbuf, "dtype", None) != np.float32:
        return None
    O, D, I, start, R = int(O), int(D), int(I), int(start), int(R)
    if O < 0 or D <= 0 or I < 0 or start < 0 or R < 0 or start + R > D:
        return None
    _init_groups()
    rt, nk = _get_nk()
    out = rt.empty((O * R * I,), dtype=np.float32)
    total = O * R * I
    if total > 0:
        if not nk.launch("slice", _PREFIX + "slice_axis_fwd",
                         (max(1, (total + 255) // 256), 1, 1), (256, 1, 1),
                         [rt._ptr(xbuf), rt._ptr(out), _c_int(O), _c_int(D),
                          _c_int(I), _c_int(start), _c_int(R)]):
            return None
    return out


def slice_axis_bwd(gbuf, in_shape, d, start, R):
    """低层原生单轴切片伴随：g（切片输出 [O,R,I]）→ 与输入同形的 dx（切片外 0）。

    不适用/原生不可用返回 None。
    """
    if not native_ready() or getattr(gbuf, "dtype", None) != np.float32:
        return None
    shape = tuple(int(s) for s in in_shape)
    d = int(d)
    if d < 0 or d >= len(shape):
        return None
    O = 1
    for s in shape[:d]:
        O *= s
    D = shape[d]
    I = 1
    for s in shape[d + 1:]:
        I *= s
    start, R = int(start), int(R)
    if O < 0 or D <= 0 or I < 0 or start < 0 or R < 0 or start + R > D:
        return None
    _init_groups()
    rt, nk = _get_nk()
    dx = rt.empty(shape, dtype=np.float32)
    total = O * D * I
    if total > 0:
        if not nk.launch("slice", _PREFIX + "slice_axis_bwd",
                         (max(1, (total + 255) // 256), 1, 1), (256, 1, 1),
                         [rt._ptr(gbuf), rt._ptr(dx), _c_int(O), _c_int(D),
                          _c_int(I), _c_int(start), _c_int(R)]):
            return None
    return dx


def istft_core(spec2d, window, n_fft, hop, onesided, base_scale, start, full, out_len):
    """融合原生 iSTFT：spec2d CUDA f32 [B,F,T,2] × window [N] → wave [B,out_len]。

    前向 2 内核：帧级 Hermitian 扩展逆 FFT（× base × window）→ overlap-add/NOLA 归一化；
    反向 2 内核：g → dfw（按 den 归一）→ dspec（正 FFT 伴随 × s_k）。
    输出坐标 p 对应 full 坐标 p+start；p+start>=full 写 0（length 尾部补零）。
    返回 Tensor 或 None（不适用回退旧路径）。
    """
    spec2d = _as_tensor(spec2d)
    window = _as_tensor(window)
    if not (_is_cuda(spec2d) and _is_cuda(window)) or not native_ready():
        return None
    if getattr(spec2d._gpu, "dtype", None) != np.float32 or \
            getattr(window._gpu, "dtype", None) != np.float32:
        return None
    shape = tuple(int(s) for s in spec2d.shape)
    wshape = tuple(int(s) for s in window.shape)
    if len(shape) != 4 or shape[3] != 2 or len(wshape) != 1:
        return None
    B, F, Tn, _ = shape
    N = int(n_fft)
    hop = int(hop)
    start = int(start)
    full = int(full)
    out_len = int(out_len)
    if B <= 0 or Tn <= 0 or hop <= 0 or wshape[0] != N or out_len <= 0:
        return None
    if start < 0 or full <= 0 or start > full:
        return None
    if not _fft_power2_ok(N):
        return None
    one = 1 if onesided else 0
    want = (N // 2 + 1) if one else N
    if F != want:
        return None
    if full != (Tn - 1) * hop + N:
        return None
    _init_groups()
    rt, nk = _get_nk()
    shared = 8 * N
    block = (min(256, max(32, N // 2)), 1, 1)
    fgrid = (B * Tn, 1, 1)
    fw = rt.empty((B, Tn, N), dtype=np.float32)
    if not nk.launch("fft", _PREFIX + "istft_frames", fgrid, block,
                     [rt._ptr(spec2d._gpu), rt._ptr(window._gpu), rt._ptr(fw),
                      _c_int(B), _c_int(Tn), _c_int(N), _c_int(F), _c_int(one),
                      _c_float(float(base_scale))], shared=shared):
        return None
    wave = rt.empty((B, out_len), dtype=np.float32)
    total = B * out_len
    if not nk.launch("fft", _PREFIX + "istft_ola",
                     (max(1, (total + 255) // 256), 1, 1), (256, 1, 1),
                     [rt._ptr(fw), rt._ptr(window._gpu), rt._ptr(wave),
                      _c_int(B), _c_int(Tn), _c_int(N), _c_int(hop),
                      _c_int(start), _c_int(full), _c_int(out_len)]):
        return None
    need = bool(spec2d.requires_grad)
    out_t = Tensor._from_gpu(wave, requires_grad=need,
                             _parents=(spec2d,) if need else ())
    if need:
        def bw(g, grads):
            dfw = rt.empty((B, Tn, N), dtype=np.float32)
            tin = B * Tn * N
            nk.launch("fft", _PREFIX + "istft_bwd_ola",
                      (max(1, (tin + 255) // 256), 1, 1), (256, 1, 1),
                      [rt._ptr(g), rt._ptr(window._gpu), rt._ptr(dfw),
                       _c_int(B), _c_int(Tn), _c_int(N), _c_int(hop),
                       _c_int(start), _c_int(full), _c_int(out_len)])
            dspec = rt.empty((B, F, Tn, 2), dtype=np.float32)
            nk.launch("fft", _PREFIX + "istft_bwd_spec", fgrid, block,
                      [rt._ptr(dfw), rt._ptr(window._gpu), rt._ptr(dspec),
                       _c_int(B), _c_int(Tn), _c_int(N), _c_int(F), _c_int(one),
                       _c_float(float(base_scale))], shared=shared)
            _acc(grads, spec2d, dspec)
        out_t._backward = bw
    return out_t
