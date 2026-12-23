# -*- coding: utf-8 -*-
"""R115: top-level indexing/reduction ops are exposed as Tensor methods (torch-style).

x.argmax() / x.amax() / x.prod() / x.cumsum(dim) / x.softmax(dim) / x.sort(dim) / x.topk(k) ...
all delegate to the existing top-level functions (same CPU/CUDA behavior as T.<op>(x, ...)).
"""
import numpy as np
import pytest

import tgai_go.train as T

X = np.array([[3., 1., 2.], [1., 5., 4.]], np.float32)
NAMES = ("argmax", "argmin", "amax", "amin", "prod", "cumsum", "cumprod",
         "nonzero", "sort", "topk", "unique", "gather", "scatter", "scatter_add",
         "index_select", "masked_select", "roll", "triu", "tril", "diagonal",
         "logsumexp", "softmax", "log_softmax")


def test_tensor_methods_exist_and_callable():
    x = T.tensor(X.copy())
    for nm in NAMES:
        assert callable(getattr(x, nm)), "Tensor.%s 缺失" % nm
        assert callable(getattr(T.Tensor, nm))


def test_tensor_methods_match_top_level():
    x = T.tensor(X.copy())
    # unary
    assert x.argmax().to_numpy() == T.argmax(x).to_numpy()
    assert x.amax().to_numpy() == T.amax(x).to_numpy()
    assert x.prod().to_numpy() == T.prod(x).to_numpy()
    np.testing.assert_array_equal(x.cumsum(1).to_numpy(), T.cumsum(x, 1).to_numpy())
    np.testing.assert_array_equal(x.softmax(1).to_numpy(), T.softmax(x, 1).to_numpy())
    np.testing.assert_array_equal(x.log_softmax(1).to_numpy(), T.log_softmax(x, 1).to_numpy())
    np.testing.assert_array_equal(x.logsumexp(1).to_numpy(), T.logsumexp(x, 1).to_numpy())
    np.testing.assert_array_equal(x.triu().to_numpy(), T.triu(x).to_numpy())
    np.testing.assert_array_equal(x.tril(1).to_numpy(), T.tril(x, 1).to_numpy())
    np.testing.assert_array_equal(x.diagonal().to_numpy(), T.diagonal(x).to_numpy())
    np.testing.assert_array_equal(x.roll(1, 1).to_numpy(), T.roll(x, 1, 1).to_numpy())
    assert x.argmax(dim=1).to_numpy().tolist() == [0, 1]
    assert x.amax(dim=1).to_numpy().tolist() == [3.0, 5.0]


def test_tensor_methods_torch_parity_and_grad():
    torch = pytest.importorskip("torch")
    x = T.tensor(X.copy(), requires_grad=True)
    tx = torch.tensor(X.copy(), requires_grad=True)
    assert x.softmax(1).to_numpy().shape == torch.softmax(tx, 1).shape
    np.testing.assert_allclose(x.softmax(1).to_numpy(), torch.softmax(tx, 1).detach().numpy(), rtol=1e-6)
    y = x.softmax(1)
    (y * T.tensor(np.ones_like(X))).sum().backward()
    ty = torch.softmax(tx, 1)
    ty.sum().backward()
    np.testing.assert_allclose(np.asarray(x.grad), tx.grad.numpy(), rtol=1e-5, atol=1e-6)
    s = T.tensor(X.copy()).sort(dim=1); ts = torch.sort(torch.tensor(X))
    np.testing.assert_allclose(s[0].to_numpy(), ts[0].numpy(), rtol=1e-6)
    np.testing.assert_array_equal(s[1].to_numpy(), ts[1].numpy())


def test_tensor_methods_cuda_if_available():
    """CUDA 上已实现 CUDA 路径的方法（softmax/log_softmax/cumsum/triu/tril/diagonal/roll）可调用。"""
    try:
        rt = T._cuda()
        if rt is None or rt.free_device_bytes() is None:
            pytest.skip("没有可用 CUDA 设备")
    except Exception:
        pytest.skip("没有可用 CUDA 设备")
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("torch 没有 CUDA")
    x = T.tensor(X.copy()).cuda()
    tx = torch.tensor(X.copy(), device="cuda")
    np.testing.assert_allclose(x.softmax(1).to_numpy(), torch.softmax(tx, 1).cpu().numpy(), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(x.cumsum(1).to_numpy(), torch.cumsum(tx, 1).cpu().numpy(), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(x.triu().to_numpy(), tx.triu().cpu().numpy(), rtol=1e-5)
    np.testing.assert_allclose(x.diagonal().to_numpy(), tx.diagonal().cpu().numpy(), rtol=1e-5)
