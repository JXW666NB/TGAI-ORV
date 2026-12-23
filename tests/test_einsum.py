# -*- coding: utf-8 -*-
"""R104: 通用 einsum 对拍 torch.einsum（省略号 / 重复下标 / 任意操作数 / 广播 / 隐式输出）。

`T.einsum` 与 `nn_ops.einsum` 现在统一为同一general实现（以前两套：nn_ops 只支持 1~2 操作数、
无重复下标；__init__ 版本不支持省略号+重复下标）。
"""
import numpy as np
import pytest
import torch

import tgai_go.train as T
from tgai_go.train import nn_ops as O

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


@pytest.mark.parametrize("sub,shapes", CASES)
def test_einsum_matches_torch(sub, shapes):
    rng = np.random.default_rng(11)
    arrs = [rng.normal(size=s).astype(np.float32) for s in shapes]
    ours = [T.tensor(a.copy(), requires_grad=True) for a in arrs]
    out = T.einsum(sub, *ours)
    # 随机 g（不是全 1）：否则 rhs=="" 的标量输出会掩盖「g 是否乘进去」的 bug
    g = rng.normal(size=tuple(out.shape)).astype(np.float32)
    (out * T.tensor(g)).sum().backward()

    ref = [torch.from_numpy(a.copy()).requires_grad_(True) for a in arrs]
    tout = torch.einsum(sub, *ref)
    (tout * torch.from_numpy(g)).sum().backward()

    assert tuple(out.shape) == tuple(tout.shape)
    np.testing.assert_allclose(out.to_numpy(), tout.detach().numpy(),
                               rtol=1e-5, atol=1e-6, err_msg=sub)
    for o, r in zip(ours, ref):
        assert np.allclose(o.grad, r.grad.numpy(), rtol=1e-5, atol=1e-6), sub


def test_einsum_T_and_nn_ops_are_unified():
    rng = np.random.default_rng(3)
    a = rng.normal(size=(2, 3, 4)).astype(np.float32)
    b = rng.normal(size=(2, 4, 5)).astype(np.float32)
    o1 = T.einsum("...ij,...jk->...ik", T.tensor(a), T.tensor(b)).to_numpy()
    o2 = O.einsum("...ij,...jk->...ik", T.tensor(a), T.tensor(b)).to_numpy()
    np.testing.assert_array_equal(o1, o2)


def test_einsum_operand_count_mismatch_rejected():
    a = T.tensor(np.zeros((2, 2), np.float32))
    with pytest.raises(ValueError):
        O.einsum("ij,jk->ik", a)
    with pytest.raises(ValueError):
        O.einsum("ij->ji", a, a)


def test_einsum_rank_mismatch_rejected():
    a = T.tensor(np.zeros((2, 3), np.float32))
    with pytest.raises(ValueError):
        O.einsum("ijk->k", a)


def test_einsum_repeated_output_rejected():
    a = T.tensor(np.zeros((3, 3), np.float32))
    with pytest.raises(ValueError):
        O.einsum("ij->ii", a)


def test_einsum_output_label_not_in_input_rejected():
    a = T.tensor(np.zeros((2, 3), np.float32))
    with pytest.raises(ValueError):
        O.einsum("ij->ik", a)


def test_einsum_no_arrow_infers_output():
    rng = np.random.default_rng(2)
    a = rng.normal(size=(2, 3)).astype(np.float32)
    b = rng.normal(size=(3,)).astype(np.float32)
    out = O.einsum("ij,j", T.tensor(a), T.tensor(b)).to_numpy()
    want = torch.einsum("ij,j", torch.from_numpy(a), torch.from_numpy(b)).numpy()
    assert np.allclose(out, want, rtol=1e-6, atol=1e-6)
