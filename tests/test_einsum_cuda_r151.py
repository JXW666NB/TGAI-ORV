# -*- coding: utf-8 -*-
"""R151: CUDA einsum (host numpy value + CUDA Tensor shell; GpuBuf grad → numpy VJP → h2d).

Same case list as tests/test_einsum.py; values and all operand grads vs torch.einsum on CUDA.
Skip when no CUDA device.
"""
import numpy as np
import pytest

import tgai_go.train as T


def _has_cuda():
    try:
        rt = T._cuda()
        return bool(rt is not None and rt.free_device_bytes() is not None)
    except Exception:
        return False


CUDA = pytest.mark.skipif(not _has_cuda(), reason="没有可用 CUDA 设备")

CASES = [
    ("ij,jk->ik", [(4, 5), (5, 3)]),
    ("bij,bjk->bik", [(2, 4, 5), (2, 5, 3)]),
    ("bhid,bhjd->bhij", [(2, 2, 4, 8), (2, 2, 6, 8)]),
    ("i,i->", [(5,), (5,)]),
    ("ij->ji", [(3, 4)]),
    ("ij->", [(3, 4)]),
    ("...ij,...jk->...ik", [(2, 3, 4, 5), (2, 3, 5, 6)]),
    ("...ij,...jk->...ik", [(3, 4, 5), (2, 3, 5, 6)]),      # ellipsis 广播
    ("...ii->...i", [(2, 3, 3)]),                            # 重复下标（对角）
    ("...ii->...", [(2, 3, 3)]),
    ("...ij->...ji", [(2, 3, 4)]),
    ("...->", [(2, 3, 4)]),
    ("...i,i->...", [(2, 3, 4), (4,)]),
    ("ii->i", [(4, 4)]),
    ("ii->", [(4, 4)]),
    ("iji->j", [(3, 4, 3)]),
    ("ijj->i", [(3, 4, 4)]),
    ("ij,jk,kl->il", [(4, 5), (5, 3), (3, 2)]),             # 3 操作数
    ("ij,jk,ki->", [(4, 5), (5, 3), (3, 4)]),
    ("i,j,k->ijk", [(2,), (3,), (4,)]),
    ("ij,jk", [(4, 5), (5, 3)]),                             # 隐式输出
    ("...ij,...jk", [(2, 3, 4, 5), (2, 3, 5, 6)]),
    ("i,i", [(5,), (5,)]),
    ("bij,bjk->bik", [(1, 4, 5), (2, 5, 3)]),               # size-1 广播
    ("bij,bjk->bik", [(2, 4, 5), (1, 5, 3)]),
    ("...ij,...ik->...jk", [(1, 4, 5), (2, 4, 6)]),
    ("abc,cd->abd", [(2, 3, 4), (4, 5)]),
    ("ab,bc,cd->ad", [(2, 3), (3, 4), (4, 5)]),
]


@CUDA
@pytest.mark.parametrize("sub,shapes", CASES)
def test_cuda_einsum_matches_torch(sub, shapes):
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(11)
    arrs = [rng.normal(size=s).astype(np.float32) for s in shapes]
    ours = [T.tensor(a.copy(), requires_grad=True).cuda() for a in arrs]
    out = T.einsum(sub, *ours)
    assert out.device == "cuda"
    g = rng.normal(size=tuple(out.shape)).astype(np.float32)
    gt = T.tensor(g, requires_grad=False).cuda()
    (out * gt).sum().backward()

    ref = [torch.from_numpy(a.copy()).cuda().requires_grad_(True) for a in arrs]
    tout = torch.einsum(sub, *ref)
    (tout * torch.from_numpy(g).cuda()).sum().backward()

    assert tuple(out.shape) == tuple(tout.shape)
    np.testing.assert_allclose(out.to_numpy(), tout.detach().cpu().numpy(), rtol=1e-4, atol=1e-5)
    for o, r in zip(ours, ref):
        assert o.grad is not None
        assert getattr(o.grad, "device", "cpu") == "cuda"
        np.testing.assert_allclose(o.grad.to_numpy(), r.grad.cpu().numpy(), rtol=1e-4, atol=1e-5)
