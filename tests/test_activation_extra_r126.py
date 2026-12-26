# -*- coding: utf-8 -*-
"""R126: activation / numeric extras vs torch — relu6, hardtanh, celu, tanhshrink, hardshrink, softshrink,
logsigmoid/log_sigmoid, softmin, xlogy, xlog1py, logaddexp2, entr + top-level T.relu/T.tanh."""
import numpy as np
import pytest
import torch

import tgai_go.train as T

F = torch.nn.functional
X = np.array([-3.0, -1.5, 0.0, 0.5, 1.5, 3.0], np.float32)
G = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], np.float32)


def _chk(name, ofn, tfn, arr=X, rtol=1e-5, atol=1e-6):
    a = T.tensor(arr.copy(), requires_grad=True)
    b = torch.tensor(arr.copy(), requires_grad=True)
    o = ofn(a); t = tfn(b)
    np.testing.assert_allclose(o.to_numpy(), t.detach().numpy(), rtol=rtol, atol=atol, err_msg=name + " fwd")
    gg = G if len(G) == len(arr) else np.ones_like(arr)
    o.backward(gg); t.backward(torch.tensor(gg))
    np.testing.assert_allclose(np.asarray(a.grad), b.grad.numpy(), rtol=rtol * 5, atol=1e-5,
                               err_msg=name + " grad")


def test_relu6():
    _chk("relu6", T.relu6, F.relu6)
    # boundary gradients: [−1,0,1,3,5,7] → torch [0,0,1,1,1,0]
    x = T.tensor(np.array([-1.0, 0.0, 1.0, 3.0, 5.0, 7.0], np.float32), requires_grad=True)
    T.relu6(x).sum().backward()
    np.testing.assert_array_equal(np.asarray(x.grad), [0, 0, 1, 1, 1, 0])


def test_hardtanh():
    _chk("hardtanh", T.hardtanh, lambda z: F.hardtanh(z))
    _chk("hardtanh -2..2", lambda z: T.hardtanh(z, -2.0, 2.0), lambda z: F.hardtanh(z, -2.0, 2.0))
    # boundary gradients: [−1,0,1,3,5,7] with default [-1,1]
    x = T.tensor(np.array([-1.0, 0.0, 1.0, 3.0], np.float32), requires_grad=True)
    T.hardtanh(x).sum().backward()
    np.testing.assert_array_equal(np.asarray(x.grad), [0, 1, 0, 0])


def test_celu_and_tanhshrink():
    _chk("celu", T.celu, F.celu)
    _chk("celu alpha=2", lambda z: T.celu(z, 2.0), lambda z: F.celu(z, 2.0))
    _chk("tanhshrink", T.tanhshrink, F.tanhshrink, arr=np.array([-2.0, -0.5, 0.0, 0.5, 2.0], np.float32))


def test_hardshrink_softshrink():
    arr = np.array([-2.0, -0.5, -0.2, 0.0, 0.2, 0.5, 2.0], np.float32)
    _chk("hardshrink", T.hardshrink, F.hardshrink, arr=arr)
    _chk("hardshrink 1.0", lambda z: T.hardshrink(z, 1.0), lambda z: F.hardshrink(z, lambd=1.0), arr=arr)
    _chk("softshrink", T.softshrink, F.softshrink, arr=arr)
    _chk("softshrink 1.0", lambda z: T.softshrink(z, 1.0), lambda z: F.softshrink(z, lambd=1.0), arr=arr)


def test_logsigmoid_and_softmin():
    _chk("logsigmoid", T.logsigmoid, F.logsigmoid)
    assert T.log_sigmoid is T.logsigmoid
    row = np.array([[1.0, 2.0, 3.0], [-1.0, 0.0, 1.0]], np.float32)
    a = T.tensor(row.copy(), requires_grad=True); b = torch.tensor(row, requires_grad=True)
    o = T.softmin(a, dim=-1); t = F.softmin(b, dim=-1)
    np.testing.assert_allclose(o.to_numpy(), t.detach().numpy(), rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(o.to_numpy(), torch.softmax(-torch.tensor(row), -1).numpy(), rtol=1e-6)
    g = np.ones_like(row)
    o.backward(g); t.backward(torch.tensor(g))
    np.testing.assert_allclose(np.asarray(a.grad), b.grad.numpy(), rtol=1e-5, atol=1e-6)


def test_xlogy_xlog1py():
    x_np = np.array([0.0, 1.0, 2.0, 0.0], np.float32)
    y_np = np.array([0.0, 2.0, 3.0, -0.5], np.float32)
    a = T.tensor(x_np.copy(), requires_grad=True); b = T.tensor(y_np.copy(), requires_grad=True)
    o = T.xlogy(a, b); t = torch.xlogy(torch.tensor(x_np), torch.tensor(y_np))
    np.testing.assert_allclose(o.to_numpy(), t.numpy(), rtol=1e-6, atol=1e-7)
    # grad where x != 0: d/dx = log(y), d/dy = x/y（x==0 处按 torch 0/0→0）
    g = np.array([1.0, 1.0, 1.0, 0.0], np.float32)
    o.backward(g)
    # R142: 与 torch 对拍（torch: d/dx=log(y)（x==0,y>0 也算）；x==0 且 y<=0 → 0；d/dy=x/y，0/0→nan）
    ta = torch.tensor(x_np.copy(), requires_grad=True)
    tb = torch.tensor(y_np.copy(), requires_grad=True)
    torch.xlogy(ta, tb).backward(torch.tensor(g))
    np.testing.assert_allclose(np.asarray(a.grad), ta.grad.numpy(), rtol=1e-5, equal_nan=True)
    np.testing.assert_allclose(np.asarray(b.grad), tb.grad.numpy(), rtol=1e-5, equal_nan=True)
    # xlog1py
    y2 = np.array([0.0, 1.0, -0.5], np.float32)
    x2 = np.array([0.0, 1.0, 2.0], np.float32)
    o2 = T.xlog1py(T.tensor(x2), T.tensor(y2))
    t2 = torch.special.xlog1py(torch.tensor(x2), torch.tensor(y2))
    np.testing.assert_allclose(o2.to_numpy(), t2.numpy(), rtol=1e-6)


def test_logaddexp2_and_entr():
    a_np = np.array([1.0, 2.0, -1.0], np.float32); b_np = np.array([1.0, 3.0, -0.5], np.float32)
    a = T.tensor(a_np.copy(), requires_grad=True); b = T.tensor(b_np.copy(), requires_grad=True)
    o = T.logaddexp2(a, b); t = torch.logaddexp2(torch.tensor(a_np), torch.tensor(b_np))
    np.testing.assert_allclose(o.to_numpy(), t.numpy(), rtol=1e-6, atol=1e-6)
    g = np.array([1.0, 2.0, 1.0], np.float32)
    o.backward(g)
    ta = torch.tensor(a_np, requires_grad=True); tb = torch.tensor(b_np, requires_grad=True)
    torch.logaddexp2(ta, tb).backward(torch.tensor(g))
    np.testing.assert_allclose(np.asarray(a.grad), ta.grad.numpy(), rtol=1e-5, atol=1e-6)
    # entr: -x log x for x>0 else 0
    e_np = np.array([0.0, 0.5, 1.0, -0.5], np.float32)
    e = T.tensor(e_np.copy(), requires_grad=True)
    oe = T.entr(e); te = torch.special.entr(torch.tensor(e_np))
    np.testing.assert_allclose(oe.to_numpy(), te.numpy(), rtol=1e-6, atol=1e-6)   # x<0 → -inf (torch)
    # gradient only at x>0 (x<=0 → 0 grad)
    e2_np = np.array([0.0, 0.5, 1.0], np.float32)
    e2 = T.tensor(e2_np.copy(), requires_grad=True); tx = torch.tensor(e2_np, requires_grad=True)
    T.entr(e2).sum().backward(); torch.special.entr(tx).sum().backward()
    np.testing.assert_allclose(np.asarray(e2.grad), tx.grad.numpy(), rtol=1e-5, atol=1e-5)


def test_top_level_relu_tanh_and_exports():
    x = T.tensor(np.array([-1.0, 0.5, 2.0], np.float32))
    np.testing.assert_allclose(T.relu(x).to_numpy(), torch.relu(torch.tensor([-1.0, 0.5, 2.0])).numpy())
    np.testing.assert_allclose(T.tanh(x).to_numpy(), torch.tanh(torch.tensor([-1.0, 0.5, 2.0])).numpy())
    for nm in ("relu6", "hardtanh", "celu", "tanhshrink", "hardshrink", "softshrink", "logsigmoid",
               "log_sigmoid", "softmin", "xlogy", "xlog1py", "logaddexp2", "entr", "relu", "tanh"):
        assert callable(getattr(T, nm)), nm
        assert callable(getattr(T.functional, nm)), "functional." + nm
    for nm in ("relu6", "hardtanh", "celu", "tanhshrink", "hardshrink", "softshrink", "logsigmoid",
               "softmin", "xlogy", "xlog1py", "logaddexp2", "entr"):
        assert callable(getattr(x, nm)), "Tensor." + nm
