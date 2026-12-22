# -*- coding: utf-8 -*-
"""R87 / M3: CPU autocast execution simulator — dtype/numerics vs torch.autocast('cpu')."""
import os
import sys

import numpy as np
import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "python"))
import tgai_go.train as T  # noqa: E402

torch = pytest.importorskip("torch")


def _rel(a, b):
    a = np.asarray(a, np.float64); b = np.asarray(b, np.float64)
    return float(np.abs(a - b).max()) / max(1e-9, float(np.abs(b).max()))


@pytest.mark.parametrize("dt,torch_dt,tol", [("fp16", torch.float16, 5e-3), ("bf16", torch.bfloat16, 2e-2)])
def test_autocast_matmul_matches_torch_cpu(dt, torch_dt, tol):
    rng = np.random.default_rng(0)
    a = rng.normal(0, 1, (5, 3)).astype(np.float32)
    b = rng.normal(0, 1, (3, 4)).astype(np.float32)
    o = T.autocast_matmul(a, b, dtype=dt)
    with torch.autocast("cpu", dtype=torch_dt):
        y = torch.from_numpy(a.copy()) @ torch.from_numpy(b.copy())
    yf = y.float().numpy()
    assert o.shape == yf.shape and o.dtype == np.float32
    rel = _rel(o, yf)
    assert rel <= tol, (dt, rel)
    # fp32 (no autocast) is exactly the fp32 matmul
    o32 = T.autocast_matmul(a, b, dtype="fp32")
    np.testing.assert_allclose(o32, a @ b, rtol=1e-6, atol=1e-6)


def test_autocast_softmax_is_fp32_policy():
    rng = np.random.default_rng(1)
    a = rng.normal(0, 2, (4, 5)).astype(np.float32)
    s = T.autocast_softmax(a)
    ts = torch.softmax(torch.from_numpy(a.copy()), dim=-1)
    assert s.dtype == np.float32
    assert _rel(s, ts.numpy()) <= 1e-6
    # in fp16 autocast scope, softmax output dtype is still fp32 under our policy
    with T.autocast_policy(dtype="fp16"):
        assert T.autocast_dtype_for("softmax") == "fp32"
        assert T.autocast_dtype_for("matmul") == "fp16"
        s2 = T.autocast_softmax(a)
        assert s2.dtype == np.float32
        m2 = T.autocast_matmul(a, a.T)
        assert m2.dtype == np.float32  # master output stays fp32, like fp32-accumulate ORV


def test_autocast_layernorm_row_matches_torch():
    rng = np.random.default_rng(2)
    x = rng.normal(0, 1, (3, 6)).astype(np.float32)
    w = rng.normal(1, .1, (6,)).astype(np.float32)
    b = rng.normal(0, .1, (6,)).astype(np.float32)
    o = T.autocast_layernorm_row(x, w, b, eps=1e-5)
    t = torch.nn.functional.layer_norm(torch.from_numpy(x), (6,),
                                       torch.from_numpy(w), torch.from_numpy(b), eps=1e-5)
    assert _rel(o, t.numpy()) <= 1e-5


def test_autocast_cast_rounding():
    a = np.array([1.0001, -0.3333, 3.14159], np.float32)
    h = T.autocast_cast(a, dtype="fp16")
    np.testing.assert_allclose(h, a.astype(np.float16).astype(np.float32), rtol=0, atol=0)
    b = T.autocast_cast(a, dtype="bf16")
    np.testing.assert_allclose(b, torch.from_numpy(a.copy()).bfloat16().float().numpy(), rtol=0, atol=0)
    f = T.autocast_cast(a, dtype="fp32")
    np.testing.assert_array_equal(f, a)


@pytest.mark.parametrize("dt", ["fp16", "bf16"])
def test_autocast_tensor_matmul_and_backward(dt):
    rng = np.random.default_rng(3)
    a = rng.normal(0, 1, (4, 3)).astype(np.float32)
    b = rng.normal(0, 1, (3, 2)).astype(np.float32)
    ta = T.tensor(a.copy(), requires_grad=True)
    tb = T.tensor(b.copy(), requires_grad=True)
    y = T.autocast_matmul_tensor(ta, tb, dtype=dt)
    (y * y).sum().backward()
    a_low = T.autocast_cast(a, dtype=dt); b_low = T.autocast_cast(b, dtype=dt)
    yref = a_low @ b_low
    g = 2.0 * yref
    assert y.dtype == T.float32 and tuple(y.shape) == (4, 2)
    np.testing.assert_allclose(y.data, yref, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(ta.grad, g @ b_low.T, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(tb.grad, a_low.T @ g, rtol=1e-5, atol=1e-5)
    # fp32 autocast (no rounding) == plain matmul exactly
    ta2 = T.tensor(a.copy(), requires_grad=True); tb2 = T.tensor(b.copy(), requires_grad=True)
    y2 = T.autocast_matmul_tensor(ta2, tb2, dtype="fp32")
    np.testing.assert_allclose(y2.data, a @ b, rtol=1e-6, atol=1e-6)
    with pytest.raises(ValueError):
        T.autocast_matmul_tensor(ta2, T.tensor(np.zeros((2, 2), np.float32)), dtype="fp16")
    with pytest.raises(ValueError):
        T.autocast_matmul_tensor(T.tensor(np.zeros((3,), np.float32)), tb2, dtype="fp16")


def test_autocast_mlp_tensor_forward_backward_matches_rounded_reference():
    rng = np.random.default_rng(4)
    N, D, FF = 4, 5, 7
    hn = rng.normal(0, .5, (N, D)).astype(np.float32)
    w1 = rng.normal(0, .5, (FF, D)).astype(np.float32)
    w2 = rng.normal(0, .5, (FF, D)).astype(np.float32)
    w3 = rng.normal(0, .5, (D, FF)).astype(np.float32)
    # reference: fp16-rounded operands, fp32 silu*product and fp32 autograd wrt masters
    th = torch.from_numpy(hn.astype(np.float16).astype(np.float32)).requires_grad_(True)
    t1 = torch.from_numpy(w1.astype(np.float16).astype(np.float32)).requires_grad_(True)
    t2 = torch.from_numpy(w2.astype(np.float16).astype(np.float32)).requires_grad_(True)
    t3 = torch.from_numpy(w3.astype(np.float16).astype(np.float32)).requires_grad_(True)
    g = th @ t1.T; u = th @ t2.T
    act = torch.nn.functional.silu(g) * u
    y = act @ t3.T
    (y * y).sum().backward()
    ho = T.tensor(hn.copy(), requires_grad=True); a = T.tensor(w1.copy(), requires_grad=True)
    b = T.tensor(w2.copy(), requires_grad=True); c = T.tensor(w3.copy(), requires_grad=True)
    yo = T.autocast_mlp_tensor(ho, a, b, c, dtype="fp16")
    (yo * yo).sum().backward()
    assert yo.dtype == T.float32 and tuple(yo.shape) == (N, D)
    for nm, og, tg, tol in (("y", yo.data, y.detach().numpy(), 2e-3),
                            ("h", ho.grad, th.grad.numpy(), 2e-3),
                            ("W1", a.grad, t1.grad.numpy(), 2e-3),
                            ("W2", b.grad, t2.grad.numpy(), 2e-3),
                            ("W3", c.grad, t3.grad.numpy(), 2e-3)):
        rel = _rel(og, tg)
        assert rel <= tol, (nm, rel)
    # fp32 dtype path is exact vs plain ORV matmul composition
    ho2 = T.tensor(hn.copy(), requires_grad=True); a2 = T.tensor(w1.copy(), requires_grad=True)
    b2 = T.tensor(w2.copy(), requires_grad=True); c2 = T.tensor(w3.copy(), requires_grad=True)
    y32 = T.autocast_mlp_tensor(ho2, a2, b2, c2, dtype="fp32")
    yref32 = (torch.nn.functional.silu(torch.from_numpy(hn) @ torch.from_numpy(w1).T)
              * (torch.from_numpy(hn) @ torch.from_numpy(w2).T)) @ torch.from_numpy(w3).T
    np.testing.assert_allclose(y32.data, yref32.numpy(), rtol=1e-5, atol=1e-5)
    with pytest.raises(ValueError):
        T.autocast_mlp_tensor(ho2, a2, b2, T.tensor(np.zeros((D + 1, FF), np.float32)))


@pytest.mark.parametrize("dt", ["fp16", "bf16"])
def test_matmul_operator_consumes_autocast_policy_scope(dt):
    """Autocast policy scope now drives real ORV `@` on CPU: outside=fp32 exact,
    inside fp16/bf16 → rounded-operand matmul + autograd; nesting restores."""
    rng = np.random.default_rng(5)
    a = rng.normal(0, 1, (5, 4)).astype(np.float32)
    b = rng.normal(0, 1, (4, 3)).astype(np.float32)
    ta = T.tensor(a.copy(), requires_grad=True); tb = T.tensor(b.copy(), requires_grad=True)
    y0 = ta @ tb
    np.testing.assert_allclose(y0.data, a @ b, rtol=1e-6, atol=1e-6)
    (y0 * y0).sum().backward()
    g0a = ta.grad.copy(); g0b = tb.grad.copy()
    ta.grad = None; tb.grad = None
    with T.autocast_policy(dtype=dt):
        y1 = ta @ tb
        (y1 * y1).sum().backward()
    al = T.autocast_cast(a, dtype=dt); bl = T.autocast_cast(b, dtype=dt)
    yref = al @ bl; g = 2.0 * yref
    np.testing.assert_allclose(y1.data, yref, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(ta.grad, g @ bl.T, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(tb.grad, al.T @ g, rtol=1e-5, atol=1e-5)
    # fp16/bf16 value differs from fp32 (sanity that rounding actually applied)
    assert _rel(y1.data, y0.data) > 0
    # after leaving scope: back to exact fp32
    ta.grad = None; tb.grad = None
    y2 = ta @ tb
    np.testing.assert_allclose(y2.data, a @ b, rtol=1e-6, atol=1e-6)
    # nested bf16 inside fp16 scope works
    with T.autocast_policy(dtype="fp16"):
        with T.autocast_policy(dtype="bf16"):
            yn = ta @ tb
        np.testing.assert_allclose(yn.data, T.autocast_cast(a, "bf16") @ T.autocast_cast(b, "bf16"),
                                   rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose((ta @ tb).data,
                                   T.autocast_cast(a, "fp16") @ T.autocast_cast(b, "fp16"),
                                   rtol=1e-6, atol=1e-6)
