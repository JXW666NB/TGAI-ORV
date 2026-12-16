# -*- coding: utf-8 -*-
"""训练可观测性通用工具：6σ 尖峰检测、BPB/PPL 换算、均值统计。

对齐 PyTorch `train_v3.py::Trainer.check_spike`（OLMo-core 口径）：
  * 维护长度 `window`（默认 128）的滚动 loss 窗口；
  * 至少 20 个样本才开始检测；
  * 用**当前值之前**的样本（`window[:-1]`）计算总体均值/总体标准差（`ddof=0`）；
  * `sd <= 1e-9` 不判尖峰；`z = (loss - mean) / sd`；`z > sigma` 判尖峰（严格大于）。
注意：输入 loss 应与检测口径一致（PyTorch trainer 用 CE-only 的 logged loss）。
"""
import math
import numpy as np


__all__ = ["SpikeDetector", "bpb_from_loss", "ppl_from_loss", "val_metrics"]


class SpikeDetector(object):
    def __init__(self, window=128, sigma=6.0, min_window=20):
        self.window = int(window)
        self.sigma = float(sigma)
        self.min_window = int(min_window)
        if self.window < 1:
            raise ValueError("SpikeDetector window 必须 >= 1（实际 %r）" % (window,))
        if self.min_window < 1:
            raise ValueError("SpikeDetector min_window 必须 >= 1（实际 %r）"
                             % (min_window,))
        self.values = []

    def check(self, loss):
        """追加当前 loss 并检测；返回 {spike, z, mean, std, n}（无统计时 mean/std/z=None）。"""
        x = float(loss)
        self.values.append(x)
        if len(self.values) > self.window:
            self.values.pop(0)
        if len(self.values) < self.min_window:
            return {"spike": False, "z": None, "mean": None, "std": None,
                    "n": len(self.values)}
        arr = np.asarray(self.values[:-1], dtype=np.float64)
        mu = float(arr.mean())
        sd = float(arr.std())
        if sd <= 1e-9:
            return {"spike": False, "z": 0.0, "mean": mu, "std": sd,
                    "n": len(self.values)}
        z = (x - mu) / sd
        return {"spike": bool(z > self.sigma), "z": float(z), "mean": mu,
                "std": sd, "n": len(self.values)}


def bpb_from_loss(loss, bytes_per_token):
    """BPB = loss_nat / (bytes_per_token * ln2)（与 PyTorch train_v3 相同）。"""
    bpt = float(bytes_per_token)
    if not (bpt > 0.0):
        raise ValueError("bytes_per_token 必须 > 0（实际 %r）" % (bytes_per_token,))
    return float(loss) / (bpt * math.log(2.0))


def ppl_from_loss(loss):
    """PPL = exp(loss_nat)。"""
    return math.exp(float(loss))


def val_metrics(loss, bytes_per_token):
    """验证指标 bundle（字段名与 PyT history 对齐）。"""
    lv = float(loss)
    bpt = float(bytes_per_token)
    return {"val": lv, "ppl": ppl_from_loss(lv),
            "bpb": bpb_from_loss(lv, bpt),
            "bpb_k": bpt * math.log(2.0), "bytes_per_token": bpt}

