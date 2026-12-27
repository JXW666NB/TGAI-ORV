# -*- coding: utf-8 -*-
"""R231: 音频 dB 变换 —— amplitude_to_db / power_to_db / db_to_amplitude / db_to_power
vs torchaudio 2.11 (AmplitudeToDB / DB_to_amplitude) 前向 + 梯度对拍。"""
import numpy as np
import pytest

import tgai_go.train as T

torch = pytest.importorskip("torch")
torchaudio = pytest.importorskip("torchaudio")
import torchaudio.functional as AF  # noqa: E402
import torchaudio.transforms as AT  # noqa: E402


def _rel(a, b):
    if hasattr(a, "to_numpy"):
        a = a.to_numpy()
    if hasattr(b, "to_numpy"):
        b = b.to_numpy()
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    return float(np.abs(a - b).max() / max(1e-9, float(np.abs(b).max())))


def test_amplitude_power_to_db_values():
    rng = np.random.default_rng(41)
    # 含极小值（触发 amin clamp）与大值
    x = rng.uniform(1e-3, 5.0, size=(2, 4, 70)).astype(np.float32)
    x.reshape(-1)[:20] = rng.uniform(1e-14, 1e-8, 20).astype(np.float32)
    for top in (None, 80.0, 40.0, 0.0):
        for stype, fn in (("magnitude", T.amplitude_to_db), ("power", T.power_to_db)):
            yo = fn(T.tensor(x.copy()), top_db=top)
            ref = AT.AmplitudeToDB(stype=stype, top_db=top)(torch.from_numpy(x.copy()))
            assert _rel(yo, ref) < 2e-5, (stype, top)
    # 对齐 torchaudio.functional.amplitude_to_DB（显式 multiplier / amin / db_multiplier）
    for stype, mult, fn in (("magnitude", 20.0, T.amplitude_to_db), ("power", 10.0, T.power_to_db)):
        for ref_v in (1.0, 2.0, 0.5):
            yo = fn(T.tensor(x.copy()), amin=1e-10, top_db=None, ref=ref_v)
            rt = AF.amplitude_to_DB(torch.from_numpy(x.copy()), mult, 1e-10,
                                    np.log10(max(1e-10, ref_v)), None)
            assert _rel(yo, rt) < 2e-5, (stype, ref_v)


def test_amplitude_power_to_db_grads():
    rng = np.random.default_rng(42)
    x = rng.uniform(1e-4, 5.0, size=(2, 3, 5)).astype(np.float32)
    for top in (None, 80.0, 40.0):
        for stype, fn in (("magnitude", T.amplitude_to_db), ("power", T.power_to_db)):
            xo = T.tensor(x.copy(), requires_grad=True)
            yo = fn(xo, top_db=top)
            xt = torch.from_numpy(x.copy()).requires_grad_(True)
            yt = AT.AmplitudeToDB(stype=stype, top_db=top)(xt)
            gw = rng.normal(size=tuple(yt.shape)).astype(np.float32)
            (yo * T.tensor(gw.copy())).sum().backward()
            yt.backward(torch.from_numpy(gw.copy()))
            assert _rel(xo.grad, xt.grad) < 5e-4, (stype, top)


def test_db_to_amplitude_power():
    rng = np.random.default_rng(43)
    x = rng.uniform(-60.0, 6.0, size=(2, 3, 4)).astype(np.float32)
    for ref, power in ((1.0, 0.5), (2.0, 0.5), (1.0, 1.0), (0.25, 0.75)):
        yo = T.db_to_amplitude(T.tensor(x.copy()), ref=ref, power=power)
        yt = AF.DB_to_amplitude(torch.from_numpy(x.copy()), ref=ref, power=power)
        assert _rel(yo, yt) < 2e-5
    yo = T.db_to_power(T.tensor(x.copy()), ref=2.0)
    yt = AF.DB_to_amplitude(torch.from_numpy(x.copy()), ref=2.0, power=1.0)
    assert _rel(yo, yt) < 2e-5
    # 梯度（exp 组合天然可微）
    xo = T.tensor(x.copy(), requires_grad=True)
    y = T.db_to_power(xo, ref=2.0)
    y.sum().backward()
    xt = torch.from_numpy(x.copy()).requires_grad_(True)
    yt = AF.DB_to_amplitude(xt, ref=2.0, power=1.0)
    yt.sum().backward()
    assert _rel(xo.grad, xt.grad) < 5e-4


def test_db_errors():
    x = T.tensor(np.ones((2, 3), np.float32))
    with pytest.raises(ValueError):
        T.amplitude_to_db(x, amin=0.0)
    with pytest.raises(ValueError):
        T.power_to_db(x, top_db=-1.0)
