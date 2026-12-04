# -*- coding: utf-8 -*-
"""int8 优化器状态放主机内存（pinned 版）—— 单卡 5B/7B 训练的关键开关。

## 为什么需要

4090 48GB 上，5B 参数光「fp32 权重 + fp32 梯度」就约 40.5 GB（37.7 GiB），
GPU 侧若再放优化器状态（int8 约 2.125 B/参数 = 10.6 GB）必然 OOM。
本实现把 m/v 状态常驻**页锁定（pinned）主机内存**，按 chunk 流式搬进 GPU，
用现有 `adamw_multi_int8` 内核算完再搬回。

## 数值

与 `--opt int8gpu --allow-lossy-int8` **完全一致**：同一个内核、同一套 blockwise
absmax 量化、同一组超参；chunk 只影响参数分组，不改变任何逐元素计算。
主机↔设备传的是 int8 量化值 + fp32 scale，字节级无损。

## 代价

每步 2 × 状态字节的 PCIe 往返（int8 2.125 B/参数）：5B ≈ 21 GB/步。

## 实测（RTX 4090 48GB, d1280/L46/seq512, 5.07B）

    权重+梯度 37.7 GiB + 激活 ≈ 38.35 GiB 峰值，3.9 s/步（pageable 版）。
    pinned 版目标：把往返带宽从 ~6.7 GB/s 提到 >12 GB/s。
"""
import numpy as np

__all__ = ["Int8AdamWOffload"]


class _DevView(object):
    """设备缓冲的一个偏移视图：内核只看 `.ptr` / `.n`。"""
    __slots__ = ("ptr", "n", "nbytes")

    def __init__(self, base_ptr, off_bytes, n, itemsize):
        self.ptr = int(base_ptr) + int(off_bytes)
        self.n = int(n)
        self.nbytes = int(n) * int(itemsize)


class Int8AdamWOffload(object):
    """int8 分块 AdamW，m/v 状态常驻 pinned 主机内存（CUDA 训练循环用）。

    接口与 `Int8AdamWGpu` 对齐：`lr` 属性（调度器直接改它）、`zero_grad()`、
    `step(grad_scale=...)`。
    """

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.95), eps=1e-8,
                 weight_decay=0.1, block=64, chunk_params=32 * 1024 * 1024):
        import tgai_go.train as T

        self.params = list(params)
        self.lr = float(lr)
        self.b1 = float(betas[0])
        self.b2 = float(betas[1])
        self.eps = float(eps)
        self.wd = float(weight_decay)
        self.block = int(block)
        self.chunk_params = int(chunk_params)
        if self.block <= 0 or self.block % 32 != 0:
            raise ValueError("block 必须是 32 的正整数倍（当前 %d）" % self.block
                             + "。修法：用 block=32/64/128/256")
        if self.chunk_params <= 0:
            raise ValueError("chunk_params 必须为正（当前 %d）" % self.chunk_params
                             + "。修法：用 --opt-chunk-mb 传入 ≥8 的值")
        self.t = 0
        rt = T._cuda()
        self._rt = rt
        for p in self.params:
            if getattr(p, "device", "cpu") != "cuda":
                raise ValueError("Int8AdamWOffload 只支持 CUDA 参数"
                                 + "。修法：先 T.set_default_device('cuda')")

        # ---- 固定 chunk 计划（参数按顺序切块，块内偏移预计算）----
        n_of = [int(p._gpu.n) for p in self.params]
        chunks = []
        cur, cur_n = [], 0
        for i, n in enumerate(n_of):
            if cur and cur_n + n > self.chunk_params:
                chunks.append(cur)
                cur, cur_n = [], 0
            cur.append(i)
            cur_n += n
        if cur:
            chunks.append(cur)

        self.chunks = []          # [dict(pin/arr: pinned 主机态; offs: 参数偏移)]
        host_pin_bytes = 0
        # device 侧只留一份按最大 chunk 分配的共享缓冲（否则峰值会多出整份状态的内存）
        max_n = 0
        max_nb = 0
        for idxs in chunks:
            sn = sum(n_of[i] for i in idxs)
            snb = sum((n_of[i] + self.block - 1) // self.block for i in idxs)
            max_n = max(max_n, sn)
            max_nb = max(max_nb, snb)
        self._dev_shared = {
            "mq": rt.empty((max_n,), dtype=np.int8),
            "vq": rt.empty((max_n,), dtype=np.int8),
            "ms": rt.empty((max_nb,), dtype=np.float32),
            "vs": rt.empty((max_nb,), dtype=np.float32),
        }
        self._dev_bytes = int(max_n * 2 + max_nb * 8)
        for ci, idxs in enumerate(chunks):
            sum_n = sum(n_of[i] for i in idxs)
            sum_nb = sum((n_of[i] + self.block - 1) // self.block for i in idxs)
            pin = {
                "mq": rt.host_pinned(sum_n * 1, slot=("i8off", ci, "mq")),
                "vq": rt.host_pinned(sum_n * 1, slot=("i8off", ci, "vq")),
                "ms": rt.host_pinned(sum_nb * 4, slot=("i8off", ci, "ms")),
                "vs": rt.host_pinned(sum_nb * 4, slot=("i8off", ci, "vs")),
            }
            arr = {
                "mq": pin["mq"].array(np.int8, sum_n),
                "vq": pin["vq"].array(np.int8, sum_n),
                "ms": pin["ms"].array(np.float32, sum_nb),
                "vs": pin["vs"].array(np.float32, sum_nb),
            }
            for k in arr:
                arr[k][...] = 0
            offs = []             # (param_idx, off_n, n, off_nb, nb)
            off_n = off_nb = 0
            for i in idxs:
                n = n_of[i]
                nb = (n + self.block - 1) // self.block
                offs.append((i, off_n, n, off_nb, nb))
                off_n += n
                off_nb += nb
            host_pin_bytes += sum_n * 2 + sum_nb * 8
            self.chunks.append(dict(idx=idxs, pin=pin, arr=arr,
                                    offs=offs, sum_n=sum_n, sum_nb=sum_nb))
        self._host_bytes = int(host_pin_bytes)

    def bytes_per_param(self):
        return 2.0 + 2.0 * 4.0 / float(self.block)

    def host_bytes(self):
        return self._host_bytes

    def dev_bytes(self):
        return self._dev_bytes

    def zero_grad(self):
        for p in self.params:
            p.grad = None

    def step(self, grad_scale=1.0):
        rt = self._rt
        self.t += 1
        bc1 = 1.0 - self.b1 ** self.t
        bc2 = 1.0 - self.b2 ** self.t
        gs = float(grad_scale)
        for ch in self.chunks:
            has_grad = any(self.params[i].grad is not None for i in ch["idx"])
            if not has_grad:
                continue
            # 1) 主机 pinned → 设备（4 块同步拷贝；pinned 下带宽约 12-20 GB/s）
            dev = self._dev_shared
            for k in ("mq", "vq", "ms", "vs"):
                rt.h2d_into(dev[k], ch["pin"][k].ptr,
                            nbytes=ch["arr"][k].nbytes)
            # 2) 组装内核 entries（参数/梯度在设备上，状态是 chunk 缓冲的偏移视图）
            ents = []
            for (i, off_n, n, off_nb, nb) in ch["offs"]:
                p = self.params[i]
                if p.grad is None:
                    continue
                ents.append((
                    p._gpu, p.grad._gpu,
                    _DevView(dev["mq"].ptr, off_n, n, 1),
                    _DevView(dev["vq"].ptr, off_n, n, 1),
                    _DevView(dev["ms"].ptr, off_nb * 4, nb, 4),
                    _DevView(dev["vs"].ptr, off_nb * 4, nb, 4),
                ))
            if not ents:
                continue
            rt.adamw_multi_int8(ents, self.b1, 1.0 - self.b1, self.b2,
                                1.0 - self.b2, self.lr, self.lr * self.wd,
                                self.eps, bc1, bc2, self.block, grad_scale=gs)
            # 3) 设备 → 主机 pinned（写回常驻状态）
            for k in ("mq", "vq", "ms", "vs"):
                rt.d2h_into(dev[k], ch["pin"][k].ptr,
                            nbytes=ch["arr"][k].nbytes)
        try:
            rt.f16_cache_clear()
        except Exception:  # noqa: BLE001
            pass
