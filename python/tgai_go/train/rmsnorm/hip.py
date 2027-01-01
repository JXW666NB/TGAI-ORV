# -*- coding: utf-8 -*-
"""RMSNorm 的 ROCm / HIP 实现骨架（**全部设备路径 [NEEDS_HARDWARE_CHECK]**）。

本文件提供三件可静态审阅/单测的东西：
1. `HIP_RMSNORM_SRC` —— hipRTC 可直接编译的 HIP C 源码（前向 + 反向，一块一行、shared 归约）；
2. `launch_plan(rows, d)` —— 纯函数，给出 (grid, block, shared) 配置；
3. `HipRmsNorm` —— 实现 `RmsNormKernel` 协议，但**在真机验证前拒绝假装可用**
   （`VERIFIED_ON_DEVICE = False` 时 `available()` 恒为 False，`resolve()` 自动落到 cpu）。

真机接入后的调用序列（目前未实现、未验证）：
    hiprtcCreateProgram → hiprtcCompileProgram(opts: --gpu-architecture=gfx9xx)
    → hiprtcGetCode → hipModuleLoadData → hipModuleGetFunction("rmsnorm_fwd")
    → hipMalloc/hipMemcpy(host→dev) → hipModuleLaunchKernel(grid, block, shared)
    → hipMemcpy(dev→host) → 与 cpu.ref_fwd 对拍（容差见包文档）

设计取舍（有意为之）：
* 不用 warp shuffle 归约：AMD CDNA/RDNA 的 wavefront 是 64（不是 CUDA 的 32），
  CUDA 的 `__shfl_xor_sync(mask, ...)` 在 HIP 上也没有同名 mask 版本。骨架改用 shared
  归约（线程 0 串行合并），正确性最稳、性能未调优 [NEEDS_HARDWARE_CHECK]。
* 反向 `dw` 用 `atomicAdd`（float 原子加），非确定性顺序；需要逐位可复现时另做按列独占版本。
"""
import ctypes

from .kernel import RmsNormKernel

#: 真机验证闸门：在 AMD Instinct（ROCm 6.x）或海光 DCU（DTK）上跑通本文件 + tests 并把
#: 实测记录（卡型号 / ROCm 版本 / 最大误差）写入 docs 之前，必须保持 False。
#: [NEEDS_HARDWARE_CHECK]
VERIFIED_ON_DEVICE = False

#: hipRTC 源码（HIP C）。形状约定：x/dy/dx 为 [rows, d] 行主序 float32，w/dw 为 [d]。
HIP_RMSNORM_SRC = r"""
extern "C" __global__ void rmsnorm_fwd(const float* x, const float* w, float* y,
                                       int d, float eps) {
    extern __shared__ float sh[];
    int row = blockIdx.x;
    const float* xr = x + (long long)row * d;
    float* yr = y + (long long)row * d;
    int tid = threadIdx.x, nt = blockDim.x;
    float acc = 0.f;
    for (int i = tid; i < d; i += nt) {
        float v = xr[i];
        acc += v * v;
    }
    sh[tid] = acc;
    __syncthreads();
    if (tid == 0) {
        float s = 0.f;
        for (int j = 0; j < nt; ++j) s += sh[j];
        sh[0] = s;
    }
    __syncthreads();
    float inv = rsqrtf(sh[0] / (float)d + eps);
    for (int i = tid; i < d; i += nt) {
        yr[i] = xr[i] * inv * w[i];
    }
}

extern "C" __global__ void rmsnorm_bwd(const float* dy, const float* x, const float* w,
                                       float* dx, float* dw, int d, float eps) {
    extern __shared__ float sh[];
    int row = blockIdx.x;
    const float* xr = x + (long long)row * d;
    const float* dyr = dy + (long long)row * d;
    float* dxr = dx + (long long)row * d;
    int tid = threadIdx.x, nt = blockDim.x;
    float ssq = 0.f, dot = 0.f;
    for (int i = tid; i < d; i += nt) {
        float xi = xr[i];
        float dyi = dyr[i];
        ssq += xi * xi;
        dot += dyi * xi * w[i];
    }
    sh[tid] = ssq;
    __syncthreads();
    if (tid == 0) {
        float s = 0.f;
        for (int j = 0; j < nt; ++j) s += sh[j];
        sh[0] = s;
    }
    __syncthreads();
    float sumsq = sh[0];
    __syncthreads();
    sh[tid] = dot;
    __syncthreads();
    if (tid == 0) {
        float s = 0.f;
        for (int j = 0; j < nt; ++j) s += sh[j];
        sh[16] = s;
    }
    __syncthreads();
    float dotv = sh[16];
    float inv_d = 1.f / (float)d;
    float rstd = rsqrtf(sumsq * inv_d + eps);
    float scale = rstd * rstd * rstd * inv_d;
    for (int i = tid; i < d; i += nt) {
        float xi = xr[i];
        float dyi = dyr[i];
        dxr[i] = rstd * dyi * w[i] - scale * xi * dotv;
        atomicAdd(dw + i, dyi * xi * rstd);
    }
}
"""

_HIP_LIBS = ("libamdhip64.so", "libamdhip64.so.6", "libamdhip64.so.5")
_HIPRTC_LIBS = ("libhiprtc.so", "libhiprtc.so.6", "libamdhiprtc.so", "libhiprtc.so.5")


def launch_plan(rows, d):
    """纯函数：给定 (rows, d) 返回 HIP 发射配置。

    * grid.x = rows（一块一行）；
    * block.x = min(256, max(32, next_pow2(d)))；
    * shared = block.x * 4（每线程一个 float 的归约缓冲；bwd 另用 sh[16] 做第二归约临时量）。

    实际 launch 是否合法/最优要在真机上调 [NEEDS_HARDWARE_CHECK]。
    """
    rows, d = int(rows), int(d)
    if rows < 0 or d < 1:
        raise ValueError("launch_plan: 需要 rows >= 0 且 d >= 1，收到 rows=%d d=%d" % (rows, d))
    threads = min(256, max(32, 1 << (d - 1).bit_length()))
    return {"grid": (max(rows, 1), 1, 1), "block": (threads, 1, 1), "shared": threads * 4}


def probe_hip():
    """探测 ROCm 运行时与 hipRTC 库是否存在（只 ctypes 探名字，不初始化设备）。

    返回 {"hip": 库名|None, "hiprtc": 库名|None}。**库存在 ≠ 可运行**，所以本函数只用于
    诊断；`HipRmsNorm.available()` 还受 `VERIFIED_ON_DEVICE` 闸门约束。
    """
    found = {}
    for key, names in (("hip", _HIP_LIBS), ("hiprtc", _HIPRTC_LIBS)):
        found[key] = None
        for n in names:
            try:
                ctypes.CDLL(n)
            except OSError:
                continue
            found[key] = n
            break
    return found


class HipRmsNorm(RmsNormKernel):
    """ROCm / HIP 后端骨架。

    `available()` 只有在「真机验证闸门已打开 + 两个库都在」时才为 True；
    否则一律 False，`resolve()` 会自动落到 cpu。`fwd`/`bwd` 目前直接抛
    NotImplementedError（带 [NEEDS_HARDWARE_CHECK]），**不冒充能跑**。
    """

    name = "hip"

    @classmethod
    def available(cls):
        if not VERIFIED_ON_DEVICE:
            return False
        found = probe_hip()
        return bool(found.get("hip") and found.get("hiprtc"))

    def fwd(self, x, w, eps):
        raise NotImplementedError(
            "HipRmsNorm.fwd 尚未实现/未在真机验证 [NEEDS_HARDWARE_CHECK]：需在 AMD Instinct（ROCm 6.x）"
            "或海光 DCU（DTK）上完成 hiprtc 编译 + hipModuleLaunchKernel 发射，并与 rmsnorm.cpu.ref_fwd "
            "对拍后才可开放（容差见包文档）。当前请用 backend='cpu'；HIP 源码见 HIP_RMSNORM_SRC，"
            "配置见 launch_plan()。")

    def bwd(self, dy, x, w, eps):
        raise NotImplementedError(
            "HipRmsNorm.bwd 尚未实现/未在真机验证 [NEEDS_HARDWARE_CHECK]：同上，需真机发射并与 "
            "rmsnorm.cpu.ref_bwd 对拍。当前请用 backend='cpu'。")
