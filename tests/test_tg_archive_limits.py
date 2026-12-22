# -*- coding: utf-8 -*-
"""R55 / M1: TGArchive safe-OBJ recursion/node/size limits and malformed inputs."""
import json
import os
import sys

import numpy as np
import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "python"))

from tgai_go.train import tg_archive as TA  # noqa: E402


def _deep_list(n):
    x = 0
    for _ in range(n):
        x = [x]
    return x


def _payload(manifest, blob=b""):
    js = json.dumps(manifest).encode("utf-8")
    return TA._OBJ_MAGIC + TA._HDR.pack(len(js)) + js + blob


def test_encode_rejects_too_deep_nesting(tmp_path):
    p = str(tmp_path / "deep.tg")
    with pytest.raises(ValueError, match="嵌套深度"):
        TA.tg_save(p, _deep_list(TA._MAX_DEPTH + 5), allow_objects=False)
    # within limit still works
    TA.tg_save(str(tmp_path / "ok.tg"), _deep_list(20), allow_objects=False)


def test_encode_rejects_too_many_nodes(tmp_path, monkeypatch):
    monkeypatch.setattr(TA, "_MAX_NODES", 50)
    with pytest.raises(ValueError, match="节点数"):
        TA.tg_save(str(tmp_path / "many.tg"), list(range(200)), allow_objects=False)


def test_encode_rejects_oversized_array(tmp_path, monkeypatch):
    monkeypatch.setattr(TA, "_MAX_ARRAY_BYTES", 64)
    with pytest.raises(ValueError, match="过大"):
        TA.tg_save(str(tmp_path / "big.tg"), np.zeros(100, np.float32), allow_objects=False)


def test_decode_rejects_deep_manifest():
    node = {"t": "scalar", "v": 0}
    for _ in range(TA._MAX_DEPTH + 5):
        node = {"t": "list", "items": [node]}
    payload = _payload({"format": "tg_archive/1", "mode": "safe", "blob_len": 0,
                        "root": node})
    with pytest.raises(TA.TGArchiveError, match="嵌套深度"):
        TA._decode_safe(payload)


def test_decode_rejects_malformed_nodes_and_arrays():
    root = {"t": "list", "items": [{"t": "nope"}]}
    with pytest.raises(TA.TGArchiveError, match="unknown OBJ node type|malformed"):
        TA._decode_safe(_payload({"format": "tg_archive/1", "mode": "safe", "blob_len": 0,
                                  "root": root}))
    with pytest.raises(TA.TGArchiveError):
        TA._decode_safe(_payload({"format": "tg_archive/1", "mode": "safe", "blob_len": 4,
                                  "root": {"t": "array", "dtype": "<f4", "shape": [10 ** 9],
                                           "nbytes": 4, "off": 0}}, b"\0" * 4))
    with pytest.raises(TA.TGArchiveError):
        TA._decode_safe(_payload({"format": "tg_archive/1", "mode": "safe", "blob_len": 4,
                                  "root": {"t": "array", "dtype": "<f4", "shape": [-1],
                                           "nbytes": 4, "off": 0}}, b"\0" * 4))
    with pytest.raises(TA.TGArchiveError):
        TA._decode_safe(_payload({"format": "tg_archive/1", "mode": "safe", "blob_len": 0,
                                  "root": "not-a-node"}))
    with pytest.raises(TA.TGArchiveError):
        TA._decode_safe(_payload({"format": "tg_archive/1", "mode": "safe", "blob_len": 99,
                                  "root": {"t": "scalar", "v": 1}}, b"\0"))
    with pytest.raises(TA.TGArchiveError):
        TA._decode_safe(TA._OBJ_MAGIC + b"\0" * 3)


def test_decode_rejects_shape_byte_length_mismatch():
    blob = b"\0" * 12
    node = {"t": "array", "dtype": "<f4", "shape": [2], "nbytes": 4, "off": 0}
    with pytest.raises(TA.TGArchiveError, match="byte length mismatch|out of bounds|malformed"):
        TA._decode_safe(_payload({"format": "tg_archive/1", "mode": "safe", "blob_len": 12,
                                  "root": node}, blob))
