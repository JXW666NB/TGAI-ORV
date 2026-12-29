# -*- coding: utf-8 -*-
"""R248: .TG checkpoint unpack path-traversal safety + legitimate roundtrip.

Review finding: `tg_load_checkpoint` / `tg_unpack_checkpoint_stream` validated
only `arrays` paths and missed `json` / `blobs`; the old check also missed
Windows `..\\` separators.  `_safe_out_path` now guards all three kinds.
"""
import json
import os

import numpy as np
import pytest

from tgai_go.train import tg_archive as A


def _evil_obj(rel):
    return {
        "format": A._CKPT_FORMAT,
        "arrays": {},
        "json": {rel: {"pwned": True}},
        "blobs": {},
    }


@pytest.mark.parametrize("rel", [
    "../escape.json",
    "..\\escape_win.json",
    "sub/../../escape_sub.json",
    "/abs_escape.json",
    "C:\\abs_win.json",
    "..\\..\\nest_escape.json",
])
def test_load_checkpoint_rejects_traversal(tmp_path, rel):
    tgp = tmp_path / "evil.tg"
    out = tmp_path / "out"
    out.mkdir()
    A.tg_save(str(tgp), _evil_obj(rel))
    with pytest.raises(A.TGArchiveError):
        A.tg_load_checkpoint(str(tgp), out_dir=str(out))
    # nothing may be written outside out_dir
    assert not (tmp_path / "escape.json").exists()
    assert not (tmp_path / "escape_win.json").exists()
    assert not (tmp_path / "escape_sub.json").exists()
    assert not (tmp_path / "nest_escape.json").exists()
    assert not os.path.exists("/abs_escape.json")


def _write_stream_obj(path, obj):
    manifest, blob = A._encode_safe(obj)
    arc = {"kind": "tg_archive", "schema": 1, "mode": "safe",
           "requires_objects": False, "kind_hint": "object",
           "metadata": {"format": A._CKPT_FORMAT, "streamed": True}}
    A._write_tg4_obj_stream(str(path), manifest, arc, [])


@pytest.mark.parametrize("rel", [
    "../stream_escape.json",
    "..\\stream_escape_win.json",
    "sub/../../stream_escape_sub.json",
])
def test_unpack_checkpoint_stream_rejects_traversal(tmp_path, rel):
    tgp = tmp_path / "evil_stream.tg"
    out = tmp_path / "out"
    out.mkdir()
    _write_stream_obj(tgp, _evil_obj(rel))
    with pytest.raises(A.TGArchiveError):
        A.tg_unpack_checkpoint_stream(str(tgp), str(out))
    assert not (tmp_path / "stream_escape.json").exists()
    assert not (tmp_path / "stream_escape_win.json").exists()
    assert not (tmp_path / "stream_escape_sub.json").exists()


def test_load_checkpoint_blob_traversal_rejected(tmp_path):
    tgp = tmp_path / "evil_blob.tg"
    out = tmp_path / "out"
    out.mkdir()
    obj = {"format": A._CKPT_FORMAT, "arrays": {}, "json": {},
           "blobs": {"../escape.bin": b"pwn"}}
    A.tg_save(str(tgp), obj)
    with pytest.raises(A.TGArchiveError):
        A.tg_load_checkpoint(str(tgp), out_dir=str(out))
    assert not (tmp_path / "escape.bin").exists()


def test_safe_out_path_allows_nested_relative():
    root = os.path.abspath(os.path.join("some", "root"))
    p = A._safe_out_path(root, "sub/dir/file.json")
    assert p == os.path.join(root, "sub", "dir", "file.json")


def _make_ckpt_dir(d):
    d = str(d)
    os.makedirs(d, exist_ok=True)
    np.save(os.path.join(d, "model.npy"), np.arange(6, dtype=np.float32).reshape(2, 3))
    with open(os.path.join(d, "meta.json"), "w", encoding="utf-8") as f:
        json.dump({"step": 7, "ok": True}, f)
    with open(os.path.join(d, "raw.bin"), "wb") as f:
        f.write(b"\x00\x01hello\xff")
    return d


def test_pack_load_checkpoint_roundtrip(tmp_path):
    src = _make_ckpt_dir(tmp_path / "src")
    tgp = tmp_path / "ckpt.tg"
    out = tmp_path / "out"
    out.mkdir()
    A.tg_pack_checkpoint(str(tgp), src)
    A.tg_load_checkpoint(str(tgp), out_dir=str(out))
    assert np.array_equal(np.load(str(out / "model.npy")), np.arange(6, dtype=np.float32).reshape(2, 3))
    assert json.loads((out / "meta.json").read_text(encoding="utf-8")) == {"step": 7, "ok": True}
    assert (out / "raw.bin").read_bytes() == b"\x00\x01hello\xff"


def test_pack_unpack_checkpoint_stream_roundtrip(tmp_path):
    src = _make_ckpt_dir(tmp_path / "src")
    tgp = tmp_path / "ckpt_stream.tg"
    out = tmp_path / "out"
    out.mkdir()
    A.tg_pack_checkpoint_stream(str(tgp), src)
    sm = A.tg_unpack_checkpoint_stream(str(tgp), str(out))
    assert sm["n_arrays"] == 1 and sm["n_json"] == 1 and sm["n_blobs"] == 1
    assert np.array_equal(np.load(str(out / "model.npy")), np.arange(6, dtype=np.float32).reshape(2, 3))
    assert json.loads((out / "meta.json").read_text(encoding="utf-8")) == {"step": 7, "ok": True}
    assert (out / "raw.bin").read_bytes() == b"\x00\x01hello\xff"
