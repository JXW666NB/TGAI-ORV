# -*- coding: utf-8 -*-
"""R191: .TG ↔ .pt interop (tg_save/tg_load ↔ torch.save/torch.load)."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from tgai_go.train import tg_archive as A
from tgai_go.train import tg_pt as TP


class _Custom:
    def __init__(self, x):
        self.x = x


def test_pt_to_tg_to_pt_roundtrip(tmp_path):
    sd = {"w": torch.randn(3, 4), "b": torch.zeros(4), "step": 7,
          "name": "x", "emb": torch.arange(12).reshape(3, 4)}
    pt = tmp_path / "a.pt"
    tg = tmp_path / "a.tg"
    pt2 = tmp_path / "b.pt"
    torch.save(sd, pt)
    TP.pt_to_tg(pt, tg)
    info = A.tg_inspect(tg)
    assert info["is_tg_archive"] and info["mode"] == "safe"
    obj = A.tg_load(tg)
    assert isinstance(obj["w"], np.ndarray) and obj["w"].shape == (3, 4)
    assert obj["step"] == 7 and obj["name"] == "x"
    TP.tg_to_pt(tg, pt2)
    sd2 = torch.load(pt2, weights_only=True)
    for k in ("w", "b", "emb"):
        assert torch.equal(sd2[k], sd[k]), k
    assert sd2["step"] == 7 and sd2["name"] == "x"


def test_dtypes_and_nested_containers(tmp_path):
    obj = {"a": np.arange(5, dtype=np.int64), "b": np.array([True, False]),
           "c": np.linspace(0, 1, 3, dtype=np.float64),
           "d": {"l": [1, 2.5, None, b"xy"], "t": (np.ones((2, 2), np.float32), "s")}}
    tg = tmp_path / "n.tg"
    A.tg_save(tg, obj)
    pt = tmp_path / "n.pt"
    TP.tg_to_pt(tg, pt)
    got = torch.load(pt, weights_only=True)
    assert np.array_equal(got["a"].numpy(), obj["a"])
    assert got["b"].dtype == torch.bool and got["b"].tolist() == [True, False]
    assert got["c"].dtype == torch.float64
    assert got["d"]["l"][:3] == [1, 2.5, None] and got["d"]["l"][3] == b"xy"
    assert isinstance(got["d"]["t"], tuple) and got["d"]["t"][1] == "s"
    assert torch.equal(got["d"]["t"][0], torch.ones((2, 2)))


def test_orv_state_dict_numpy_to_pt(tmp_path):
    """ORV state_dict（numpy 数组）→ tg_save → tg_to_pt → torch.load 对拍。"""
    sd = {"embed.weight": np.arange(24, dtype=np.float32).reshape(4, 6),
          "norm.weight": np.ones(6, dtype=np.float32)}
    tg = tmp_path / "sd.tg"
    A.tg_save(tg, sd)
    pt = tmp_path / "sd.pt"
    TP.tg_to_pt(tg, pt)
    got = torch.load(pt, weights_only=True)
    assert set(got) == set(sd)
    for k in sd:
        assert np.array_equal(got[k].numpy(), sd[k])


def test_weights_only_guard_and_allow_objects(tmp_path):
    pt = tmp_path / "c.pt"
    torch.save({"obj": _Custom(3), "w": torch.ones(2)}, pt)
    with pytest.raises(Exception):
        TP.pt_to_tg(pt, tmp_path / "c.tg", weights_only=True)
    tg = tmp_path / "c.tg"
    TP.pt_to_tg(pt, tg, weights_only=False)
    info = A.tg_inspect(tg)
    assert info["requires_objects"] is True
    with pytest.raises(TypeError):
        A.tg_load(tg)                    # safe 默认拒绝 PKL
    obj = A.tg_load(tg, allow_objects=True)
    assert obj["obj"].x == 3 and obj["obj"].__class__.__name__ == "_Custom"
