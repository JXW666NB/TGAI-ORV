# -*- coding: utf-8 -*-
"""R232: (1) Conv1d/2d/3d/ConvTranspose2d、GroupNorm、AdaLNZero、Upsample 改为 nn.Module 子类
—— 嵌套进自定义 nn.Module 后 parameters()/named_parameters()/state_dict()/train()/eval()/move_module()
都能正确收集/递归；
(2) conv.py `_im2col_index_np` 向量化 + 缓存后与旧 Python 循环实现逐元素一致（idx + mask）。
"""
import numpy as np
import pytest

import tgai_go.train as T
from tgai_go.train.conv import _im2col_index_np, _out_size


def test_layer_modules_are_nn_module():
    for name in ("Conv1d", "Conv2d", "Conv3d", "ConvTranspose2d", "GroupNorm",
                 "AdaLNZero", "Upsample"):
        cls = getattr(T.nn, name)
        assert issubclass(cls, T.nn.Module), name


def test_nested_conv_groupnorm_adaln_upsample_registration():
    class Net(T.nn.Module):
        def __init__(self):
            super().__init__()
            self.c1 = T.nn.Conv2d(1, 8, 3, padding=1)
            self.gn = T.nn.GroupNorm(2, 8)
            self.up = T.nn.Upsample(scale_factor=2, mode="nearest")
            self.ada = T.nn.AdaLNZero(8)
            self.fc = T.nn.Linear(8, 4)

        def forward(self, x, cond):
            h = self.c1(x)
            h = self.gn(h)
            h = self.up(h)
            h, gate = self.ada(h, cond)
            h = h.mean(axis=(2, 3)) if hasattr(h, "mean") else h
            return h, gate

    m = Net()
    names = [n for n, _ in m.named_parameters()]
    assert "c1.weight" in names and "c1.bias" in names
    assert "gn.weight" in names and "gn.bias" in names
    assert "fc.weight" in names and "fc.bias" in names
    assert "ada.mod.weight" in names and "ada.mod.bias" in names
    # c1(80) + gn(16) + fc(36) + ada.mod(8*24+24=216) = 348
    assert len(m.parameters()) == 8
    sd = m.state_dict()
    assert set(sd.keys()) == set(names)
    assert set(n for n in names if n.startswith("c1.")) <= set(sd.keys())

    rng = np.random.default_rng(0)
    x = T.tensor(rng.normal(size=(2, 1, 4, 4)).astype(np.float32))
    cond = T.tensor(rng.normal(size=(2, 1, 8)).astype(np.float32))
    y = m.c1(x)
    assert tuple(y.shape) == (2, 8, 4, 4)
    g = m.gn(y)
    assert tuple(g.shape) == (2, 8, 4, 4)
    u = m.up(g)
    assert tuple(u.shape) == (2, 8, 8, 8)
    h, gate = m.ada(u.reshape(2, 64, 8), cond)
    assert tuple(h.shape) == (2, 64, 8) and tuple(gate.shape) == (2, 1, 8)

    # train()/eval() 递归到子模块
    m.eval()
    assert m.training is False and m.c1.training is False and m.fc.training is False
    m.train()
    assert m.training is True and m.c1.training is True


def test_nested_module_state_dict_roundtrip():
    class Net(T.nn.Module):
        def __init__(self):
            super().__init__()
            self.c = T.nn.Conv2d(2, 4, 3, padding=1)
            self.l = T.nn.Linear(4, 2)

    a = Net()
    sd = {k: v.copy() for k, v in a.state_dict().items()}
    b = Net()
    b.load_state_dict(sd)
    for k in sd:
        assert np.array_equal(np.asarray(sd[k]), np.asarray(b.state_dict()[k]))
    # 前向在载入后一致
    rng = np.random.default_rng(1)
    x = T.tensor(rng.normal(size=(1, 2, 5, 5)).astype(np.float32))
    ya = a.c(x)
    yb = b.c(x)
    assert np.allclose(np.asarray(ya.data), np.asarray(yb.data), atol=1e-6)


def test_conv1d_conv3d_convtranspose2d_nested():
    class Net(T.nn.Module):
        def __init__(self):
            super().__init__()
            self.c1 = T.nn.Conv1d(3, 4, 3, padding=1)
            self.c3 = T.nn.Conv3d(2, 3, 3, padding=1)
            self.ct = T.nn.ConvTranspose2d(2, 3, 3, stride=2, padding=1, output_padding=1)

    m = Net()
    names = [n for n, _ in m.named_parameters()]
    for pre in ("c1", "c3", "ct"):
        assert pre + ".weight" in names and pre + ".bias" in names
    assert len(m.parameters()) == 6


@pytest.mark.parametrize("cfg", [
    (2, 3, 7, 8, 3, 3, 1, 1, 1, 1, 1, 1),
    (2, 4, 9, 10, 3, 2, 2, 1, 1, 2, 1, 2),
    (1, 2, 6, 6, 2, 2, 2, 2, 0, 0, 2, 2),
    (2, 2, 7, 7, 3, 3, 2, 1, 1, 1, 1, 1),
])
def test_im2col_index_vectorized_matches_bruteforce(cfg):
    N, C, H, W, kh, kw, sh, sw, ph, pw, dh, dw = cfg
    oh = _out_size(H, kh, sh, ph, dh)
    ow = _out_size(W, kw, sw, pw, dw)
    # 旧版 Python 循环参考实现（逐元素）
    total = N * oh * ow * C * kh * kw
    ref_idx = np.zeros(total, dtype=np.int64)
    ref_msk = np.zeros(total, dtype=bool)
    t = 0
    for n in range(N):
        for i in range(oh):
            ih0 = i * sh - ph
            for j in range(ow):
                iw0 = j * sw - pw
                for c in range(C):
                    base = (n * C + c) * (H * W)
                    for a in range(kh):
                        ih = ih0 + a * dh
                        for b in range(kw):
                            iw = iw0 + b * dw
                            if 0 <= ih < H and 0 <= iw < W:
                                ref_idx[t] = base + ih * W + iw
                                ref_msk[t] = True
                            t += 1
    idx, msk = _im2col_index_np(N, C, H, W, kh, kw, sh, sw, ph, pw, dh, dw, oh, ow)
    assert np.array_equal(idx, ref_idx)
    assert np.array_equal(msk, ref_msk)


def test_cuda_nested_conv_groupnorm_move_module():
    try:
        rt = T._cuda()
        if rt is None or rt.free_device_bytes() is None:
            pytest.skip("没有可用 CUDA 设备")
    except Exception:
        pytest.skip("没有可用 CUDA 设备")
    from tgai_go.train.multimodal_train import move_module

    class Net(T.nn.Module):
        def __init__(self):
            super().__init__()
            self.c1 = T.nn.Conv2d(1, 4, 3, padding=1)
            self.gn = T.nn.GroupNorm(2, 4)
            self.l = T.nn.Linear(4, 2)

        def forward(self, x):
            h = T.relu(self.c1(x))
            h = self.gn(h)
            h = h.mean(axis=3).mean(axis=2)
            return self.l(h)

    rng = np.random.default_rng(2)
    x = rng.normal(size=(2, 1, 6, 6)).astype(np.float32)
    mc = Net()
    mg = Net()
    # 复制同一组参数到两份
    for (n1, p1), (n2, p2) in zip(mc.named_parameters(), mg.named_parameters()):
        p2.data = np.asarray(p1.data, np.float32).copy()
    yc = mc(T.tensor(x.copy()))
    move_module(mg, "cuda")
    xg = T.tensor(x.copy(), device="cuda")
    yg = mg(xg)
    assert getattr(yg, "device", "cpu") == "cuda"
    assert np.allclose(yg.to_numpy(), np.asarray(yc.to_numpy()), rtol=2e-5, atol=2e-5)
    yg.sum().backward()
    for p in mg.parameters():
        assert p.grad is not None and getattr(p.grad, "device", "cpu") == "cuda"
