# -*- coding: utf-8 -*-
"""备用后端实现（参考/移植模板）。

* `tgai_go.train.backends.numpy_ref` —— NumPy 参考后端（包）：接口活文档、CPU 可测、
  新后端（ROCm / MUSA / 昇腾 / 寒武纪 / 沐曦）的对照模板。按 `backend.GROUPS` 分组一模块，
  由 `NumpyBackend` 用 Mixin 拼装；不是产品后端。

包内不 re-export、不设兼容别名：用谁就显式 `import tgai_go.train.backends.numpy_ref`。
设备相关实现（驱动、编译、kernel 发射）一律 [NEEDS_HARDWARE_CHECK]，需真机验证。
"""
