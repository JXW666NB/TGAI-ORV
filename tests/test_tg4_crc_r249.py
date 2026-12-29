# -*- coding: utf-8 -*-
"""R249: TG4 section CRC32 write + verify (metadata/object/optimizer sections; WGT opt-in).

- New writers store zlib.crc32(section_bytes) in the 32-byte section table.
- Old files with crc==0 remain readable (skip verification).
- tg_load / tg_load_checkpoint / tg_unpack_checkpoint_stream verify the sections
  they read (OBJ/PKL/OPT/ARC/NAM/TOK...); tampered payloads are rejected.
- WGT CRC is written too; `TG4.verify_section(SEC_WGT)` / `verify_all_crc()` verifies.
"""
import json
import os
import struct

import numpy as np
import pytest

from tgai_go import tg4
from tgai_go.train import tg_archive as A


def _table(path):
    raw = open(path, "rb").read()
    h = tg4._unpack_header(raw[:tg4.HEADER_BYTES])
    base, cnt = h["sect_off"], h["sect_cnt"]
    out = []
    for i in range(cnt):
        out.append(tg4._SEC.unpack_from(raw, base + i * tg4._SEC.size))
    return out


def _sections(path):
    return {typ: (off, ln, crc) for typ, flags, off, ln, al, crc in _table(path)}


def _flip_byte(path, pos):
    with open(path, "r+b") as f:
        f.seek(pos)
        b = f.read(1)
        assert len(b) == 1
        f.seek(pos)
        f.write(bytes([b[0] ^ 0x5A]))


def _zero_all_crc(path):
    raw = bytearray(open(path, "rb").read())
    h = tg4._unpack_header(bytes(raw[:tg4.HEADER_BYTES]))
    base, cnt = h["sect_off"], h["sect_cnt"]
    for i in range(cnt):
        struct.pack_into("<I", raw, base + i * tg4._SEC.size + 28, 0)
    open(path, "wb").write(bytes(raw))


def test_tg_save_writes_crc_and_verifies(tmp_path):
    p = tmp_path / "obj.tg"
    A.tg_save(str(p), {"x": np.arange(8, dtype=np.float32), "s": "hi"})
    secs = _sections(str(p))
    for typ in (tg4.SEC_OBJ, tg4.SEC_ARC, tg4.SEC_NAM):
        assert typ in secs and secs[typ][2] != 0
    obj = A.tg_load(str(p))
    assert obj["s"] == "hi" and np.array_equal(obj["x"], np.arange(8, dtype=np.float32))
    r = tg4.TG4(str(p))
    try:
        assert r.verify_all_crc() is True
    finally:
        r.close()


def test_tg_load_rejects_tampered_obj(tmp_path):
    p = tmp_path / "obj.tg"
    A.tg_save(str(p), {"x": np.arange(64, dtype=np.float32)})
    off, ln, _ = _sections(str(p))[tg4.SEC_OBJ]
    _flip_byte(str(p), off + ln // 2)
    with pytest.raises(ValueError):
        A.tg_load(str(p))


def test_tg_load_rejects_tampered_pickle(tmp_path):
    p = tmp_path / "pkl.tg"
    A.tg_save(str(p), {"a": [1, 2, 3]}, allow_objects=True)
    secs = _sections(str(p))
    assert tg4.SEC_PICKLE in secs
    off, ln, _ = secs[tg4.SEC_PICKLE]
    _flip_byte(str(p), off + ln // 2)
    with pytest.raises(ValueError):
        A.tg_load(str(p), allow_objects=True)


def test_tg_load_with_optimizer_rejects_tampered_opt(tmp_path):
    p = tmp_path / "opt.tg"
    A.tg_save(str(p), {"w": np.ones(4, dtype=np.float32)},
              optimizer={"state": {"m": np.zeros(4, dtype=np.float32)}, "t": 3})
    secs = _sections(str(p))
    assert tg4.SEC_OPT in secs and secs[tg4.SEC_OPT][2] != 0
    obj, opt = A.tg_load(str(p), with_optimizer=True)
    assert opt["t"] == 3
    off, ln, _ = secs[tg4.SEC_OPT]
    _flip_byte(str(p), off + ln // 2)
    with pytest.raises(ValueError):
        A.tg_load(str(p), with_optimizer=True)


def test_write_tg4_crc_and_wgt_tamper(tmp_path):
    p = tmp_path / "model.tg"
    tensors = {"a": np.arange(12, dtype=np.float32).reshape(3, 4),
               "b": np.ones((2, 2), dtype=np.float32)}
    cfg = dict(A._PLACEHOLDER_CFG, n_layers=1, d_model=4, n_heads=1, head_dim=4,
               d_ff=8, vocab=16, max_seq=8, weight_dtype=tg4.DT_FP32)
    tg4.write_tg4(str(p), tensors, cfg)
    secs = _sections(str(p))
    assert secs[tg4.SEC_WGT][2] != 0 and secs[tg4.SEC_NAM][2] != 0
    r = tg4.TG4(str(p))
    try:
        assert r.verify_section(tg4.SEC_WGT) is True
        assert np.array_equal(r.get("a"), tensors["a"])
    finally:
        r.close()
    # tamper inside WGT
    off, ln, _ = secs[tg4.SEC_WGT]
    _flip_byte(str(p), off + 8)
    r = tg4.TG4(str(p))          # WGT not verified eagerly (avoids scanning GBs on open)
    try:
        with pytest.raises(ValueError):
            r.verify_section(tg4.SEC_WGT)
        with pytest.raises(ValueError):
            r.verify_all_crc()
    finally:
        r.close()


def test_write_tg4_stream_crc(tmp_path):
    p = tmp_path / "stream.tg"
    cfg = dict(A._PLACEHOLDER_CFG, n_layers=1, d_model=4, n_heads=1, head_dim=4,
               d_ff=8, vocab=16, max_seq=8, weight_dtype=tg4.DT_FP32)
    items = iter([("a", np.arange(10, dtype=np.float32)),
                  ("b", np.ones((3, 3), dtype=np.float32))])
    tg4.write_tg4_stream(str(p), items, cfg)
    secs = _sections(str(p))
    assert secs[tg4.SEC_WGT][2] != 0
    r = tg4.TG4(str(p))
    try:
        assert r.verify_all_crc() is True
        assert np.array_equal(r.get("a"), np.arange(10, dtype=np.float32))
    finally:
        r.close()


def test_stream_checkpoint_crc_and_tamper(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    np.save(str(src / "w.npy"), np.arange(6, dtype=np.float32))
    (src / "meta.json").write_text(json.dumps({"step": 1}), encoding="utf-8")
    p = tmp_path / "ckpt.tg"
    A.tg_pack_checkpoint_stream(str(p), str(src))
    secs = _sections(str(p))
    assert secs[tg4.SEC_OBJ][2] != 0
    out = tmp_path / "out"
    out.mkdir()
    sm = A.tg_unpack_checkpoint_stream(str(p), str(out))
    assert sm["n_arrays"] == 1
    assert np.array_equal(np.load(str(out / "w.npy")), np.arange(6, dtype=np.float32))
    # tamper OBJ and re-unpack -> rejected
    off, ln, _ = secs[tg4.SEC_OBJ]
    _flip_byte(str(p), off + ln // 2)
    out2 = tmp_path / "out2"
    out2.mkdir()
    with pytest.raises(ValueError):
        A.tg_unpack_checkpoint_stream(str(p), str(out2))


def test_legacy_crc_zero_files_still_readable(tmp_path):
    p = tmp_path / "legacy.tg"
    A.tg_save(str(p), {"x": np.arange(5, dtype=np.float32)})
    _zero_all_crc(str(p))
    secs = _sections(str(p))
    assert all(e[5] == 0 for e in _table(str(p)))
    obj = A.tg_load(str(p))
    assert np.array_equal(obj["x"], np.arange(5, dtype=np.float32))
    r = tg4.TG4(str(p))
    try:
        assert r.verify_section(tg4.SEC_OBJ) is True   # unsigned legacy -> skip
    finally:
        r.close()


def test_truncated_section_table_rejected(tmp_path):
    p = tmp_path / "bad.tg"
    A.tg_save(str(p), {"x": np.arange(5, dtype=np.float32)})
    raw = open(str(p), "rb").read()
    # cut off the section table entirely
    open(str(p), "wb").write(raw[:tg4.HEADER_BYTES + 8])
    with pytest.raises(ValueError):
        tg4.TG4(str(p))
