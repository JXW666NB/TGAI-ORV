# -*- coding: utf-8 -*-
"""内部/调试钩子（参考实现）：只提供判定与诚实报错，不伪装设备内核。"""


class IntrospectMixin:
    def _fn(self, name):
        """CUDA/hip 后端的 module function handle（cuModuleGetFunction）；参考后端没有内核模块。

        保留此方法只为让 `backend.report()` 的结构与真实后端一致；调用必抛错。
        真实后端实现它需要驱动的模块加载器（HIP: hipModuleGetFunction 等）——
        [NEEDS_HARDWARE_CHECK]，没有真机/驱动/工具链不得声称可用。
        """
        raise NotImplementedError(
            "numpy_ref 没有设备内核模块：_fn(%r) 仅真实设备后端可用（[NEEDS_HARDWARE_CHECK]）。"
            "修法：调用方先判 backend.supports(rt, 'native_kernels')，为 False 时走 numpy/组合实现。"
            % (name,))

    def _numpy_exact_gemm(self, M, N, K):
        """与 cuda.py 同判定：M,N<=64 且 K<=16 时 float32 matmul 视为顺序 FMA。"""
        return 0 <= int(M) <= 64 and 0 <= int(N) <= 64 and 0 <= int(K) <= 16
