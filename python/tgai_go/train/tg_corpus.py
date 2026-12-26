# -*- coding: utf-8 -*-
"""R216 — `.TG` 语料缓存（corpus cache），对标 V2.7 `train.py` 的 `.pt` 语料缓存。

两种布局共用 TGArchive safe-OBJ 容器（数组原生存，无 pickle；tg4 mmap 可读）：

1) ``orv_corpus/1`` —— **tokenized 定长窗口缓存**（V2.7 TextDataset 的
   ``inputs/targets/masks`` 缓存等价物）：
   ``arrays["inputs"]`` [N,T] int16/int32，``targets`` [N,T]，
   可选 ``masks`` [N,T] fp16/fp32（loss mask），可选 ``seg_id`` [N,T]；
   ``meta`` 带 ``count`` / ``seq_len`` / ``vocab`` 等。
   读端 ``TGCorpus`` 是 mmap 零拷贝视图（``.inputs/.targets/.masks/.seg_id``）。

2) ``orv_shard/1`` —— **一个 ORV V3 packed 分片**（``.bin`` 扁平流 / ``.npy``
   1-D/2-D / ``.npz`` 的 input_ids[+labels+seg_id]）包成一个 .TG；
   ``v3_pretrain.probe_shard`` / ``PackedCorpus._load`` 直接认（fmt="tg"）。

API::

    tg_save_corpus(path, inputs, targets, *, masks=None, seg_id=None, vocab=None, meta=None)
    tg_load_corpus(path) -> TGCorpus
    tg_pack_shard(path, src, *, bin_dtype=None, meta=None)
    tg_load_shard(path) -> {"meta", "input_ids", "labels", "seg_id"}
    tg_shard_probe(path) -> {"shape", "has_labels", "has_seg"}
"""
import json
import os

import numpy as np

from .. import tg4
from . import tg_archive as _ta
from .tg_archive import TGArchiveError, tg_save, tg_load, tg_inspect

__all__ = ["TGCorpus", "tg_save_corpus", "tg_load_corpus",
           "tg_pack_shard", "tg_load_shard", "tg_shard_probe"]

_CORPUS_FORMAT = "orv_corpus/1"
_SHARD_FORMAT = "orv_shard/1"

_BIN_DTYPES = {"uint16": np.uint16, "int16": np.int16,
               "uint32": np.uint32, "int32": np.int32, "int64": np.int64}


# ---------------------------------------------------------------------------
# raw OBJ parse (no copy of arrays; views into the tg4 mmap)
# ---------------------------------------------------------------------------
def _parse_obj_manifest(path):
    """Return (r, sec_mv, blob_mv, fields, manifest) — caller must release views."""
    r = tg4.TG4(path)
    if not r.has_section(tg4.SEC_OBJ):
        r.close()
        raise TGArchiveError("不是 tg_save 归档（缺 OBJ section）：%s" % (path,))
    off, ln = r.sections[tg4.SEC_OBJ]
    sec = memoryview(r._m)[off:off + ln]
    if bytes(sec[:len(_ta._OBJ_MAGIC)]) != _ta._OBJ_MAGIC:
        r.close()
        raise TGArchiveError("bad OBJ payload magic")
    (jlen,) = _ta._HDR.unpack_from(sec, len(_ta._OBJ_MAGIC))
    js = bytes(sec[len(_ta._OBJ_MAGIC) + _ta._HDR.size:
                    len(_ta._OBJ_MAGIC) + _ta._HDR.size + jlen])
    manifest = json.loads(js)
    blob = sec[len(_ta._OBJ_MAGIC) + _ta._HDR.size + jlen:]
    fields = {_ta._dec_value(k, b"", {}, 0, None): v
              for k, v in manifest["root"]["items"]}
    return r, sec, blob, fields, manifest


def _array_view(node, blob):
    """Build a (read-only) ndarray view for one OBJ array node."""
    dt = np.dtype(node["dtype"])
    shape = tuple(int(s) for s in node["shape"])
    nb = int(node["nbytes"])
    aoff = int(node["off"])
    if aoff < 0 or nb < 0 or aoff + nb > len(blob):
        raise TGArchiveError("OBJ array out of bounds")
    return np.frombuffer(blob, dtype=dt, count=nb // dt.itemsize,
                         offset=aoff).reshape(shape)


def _plain(node):
    """Decode a node that has no arrays (meta dict etc)."""
    return _ta._dec_value(node, b"", {}, 0, None)


# ---------------------------------------------------------------------------
# 1) tokenized window cache: orv_corpus/1
# ---------------------------------------------------------------------------
class TGCorpus(object):
    """Read-only mmap view of a `.TG` tokenized-window corpus cache.

    Attributes: ``inputs`` / ``targets`` / ``masks`` / ``seg_id`` (ndarray views,
    read-only), ``meta`` (dict), ``count``, ``seq_len``.
    ``c[i]`` -> (inputs, targets, masks-or-None) copies (V2.7 DataLoader style).
    """

    def __init__(self, path):
        self.path = path
        self._r, self._sec, self._blob, fields, _man = _parse_obj_manifest(path)
        try:
            fmt = _plain(fields["format"])
            if fmt != _CORPUS_FORMAT:
                raise TGArchiveError("不是 orv_corpus/1（format=%r）" % (fmt,))
            self.meta = _plain(fields["meta"]) or {}
            arrays = {}
            for kn, vn in fields["arrays"]["items"]:
                name = _plain(kn)
                arrays[name] = _array_view(vn, self._blob)
            self.arrays = arrays
            self.inputs = arrays.get("inputs")
            self.targets = arrays.get("targets")
            self.masks = arrays.get("masks")
            self.seg_id = arrays.get("seg_id")
            self.count = int(self.meta.get("count",
                                           self.inputs.shape[0] if self.inputs is not None else 0))
            self.seq_len = int(self.meta.get("seq_len",
                                             self.inputs.shape[1] if self.inputs is not None else 0))
        except Exception:
            self.close()
            raise

    def __len__(self):
        return self.count

    def __getitem__(self, i):
        x = np.array(self.inputs[i])
        y = np.array(self.targets[i]) if self.targets is not None else x.copy()
        m = np.array(self.masks[i]) if self.masks is not None else None
        return x, y, m

    def close(self):
        self.arrays = {}
        self.inputs = self.targets = self.masks = self.seg_id = None
        for nm in ("_blob", "_sec"):
            v = getattr(self, nm, None)
            if v is not None:
                try:
                    v.release()
                except Exception:
                    pass
                setattr(self, nm, None)
        r = getattr(self, "_r", None)
        if r is not None:
            try:
                r.close()
            except Exception:
                pass
            self._r = None

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


def tg_save_corpus(path, inputs, targets, *, masks=None, seg_id=None,
                   vocab=None, meta=None):
    """Save a tokenized fixed-window corpus cache (V2.7-style) into one `.TG`.

    inputs/targets: [count, seq_len] integer arrays (typically int16); masks:
    optional [count, seq_len] float (loss mask); seg_id optional [count, seq_len].
    """
    a = np.asarray(inputs)
    b = np.asarray(targets)
    if a.ndim != 2:
        raise ValueError("tg_save_corpus: inputs 必须是 [count, seq_len]，收到 %r"
                         % (tuple(a.shape),))
    if tuple(b.shape) != tuple(a.shape):
        raise ValueError("tg_save_corpus: targets shape %r != inputs %r"
                         % (tuple(b.shape), tuple(a.shape)))
    if not np.issubdtype(a.dtype, np.integer) or not np.issubdtype(b.dtype, np.integer):
        raise ValueError("tg_save_corpus: inputs/targets 必须是整数 dtype")
    arrays = {"inputs": a, "targets": b}
    if masks is not None:
        mk = np.asarray(masks)
        if tuple(mk.shape) != tuple(a.shape):
            raise ValueError("tg_save_corpus: masks shape %r != inputs %r"
                             % (tuple(mk.shape), tuple(a.shape)))
        arrays["masks"] = mk
    if seg_id is not None:
        sg = np.asarray(seg_id)
        if tuple(sg.shape) != tuple(a.shape):
            raise ValueError("tg_save_corpus: seg_id shape %r != inputs %r"
                             % (tuple(sg.shape), tuple(a.shape)))
        arrays["seg_id"] = sg
    m = dict(meta or {})
    m["count"] = int(a.shape[0])
    m["seq_len"] = int(a.shape[1])
    if vocab is not None:
        m["vocab"] = int(vocab)
    obj = {"format": _CORPUS_FORMAT, "meta": m, "arrays": arrays}
    tg_save(path, obj, metadata={"format": _CORPUS_FORMAT,
                                 "kind": "tokenized_windows",
                                 "count": m["count"], "seq_len": m["seq_len"]})
    return path


def tg_load_corpus(path):
    """Open a `.TG` tokenized-window corpus cache -> TGCorpus (mmap views)."""
    return TGCorpus(path)


# ---------------------------------------------------------------------------
# 2) ORV V3 packed shard -> .TG (orv_shard/1), readable by PackedCorpus
# ---------------------------------------------------------------------------
def tg_pack_shard(path, src, *, bin_dtype=None, meta=None):
    """Wrap ONE ORV V3 shard (.bin flat stream / .npy 1-D or 2-D / .npz) in a .TG.

    The archive stores ``arrays["input_ids"]`` (+ optional ``labels``/``seg_id``)
    plus a ``meta`` dict (shape/source/has_labels...).  ``probe_shard`` sees
    fmt="tg"; ``PackedCorpus._load`` reads it via ``tg_load_shard``.
    """
    src = os.path.abspath(src)
    ext = os.path.splitext(src)[1].lower()
    arrays = {}
    if ext == ".npz":
        with np.load(src) as z:
            names = set(z.files)
            if "input_ids" not in names:
                raise ValueError("npz shard 缺 input_ids: %s" % (src,))
            arrays["input_ids"] = np.asarray(z["input_ids"])
            if "labels" in names:
                arrays["labels"] = np.asarray(z["labels"])
            if "seg_id" in names:
                arrays["seg_id"] = np.asarray(z["seg_id"])
    elif ext == ".npy":
        arrays["input_ids"] = np.asarray(np.load(src, mmap_mode="r"))
    elif ext == ".bin":
        if not bin_dtype:
            raise ValueError("tg_pack_shard: .bin 需要 bin_dtype（uint16/uint32/...）")
        dt = _BIN_DTYPES.get(str(bin_dtype))
        if dt is None:
            raise ValueError("tg_pack_shard: 不支持的 bin_dtype %r" % (bin_dtype,))
        arrays["input_ids"] = np.asarray(np.memmap(src, dtype=dt, mode="r"))
    else:
        raise ValueError("tg_pack_shard: 不支持源格式 %r（.bin/.npy/.npz）" % (ext,))
    ids = arrays["input_ids"]
    if ids.ndim not in (1, 2):
        raise ValueError("tg_pack_shard: input_ids 维度应为 1 或 2，收到 %r"
                         % (tuple(ids.shape),))
    m = dict(meta or {})
    m["format"] = _SHARD_FORMAT
    m["source"] = os.path.basename(src)
    m["shape"] = [int(s) for s in ids.shape]
    obj = {"format": _SHARD_FORMAT, "meta": m, "arrays": arrays}
    tg_save(path, obj, metadata={"format": _SHARD_FORMAT, "kind": "token_shard",
                                 "shape": [int(s) for s in ids.shape],
                                 "has_labels": bool("labels" in arrays),
                                 "has_seg": bool("seg_id" in arrays)})
    return path


def tg_load_shard(path):
    """Read an orv_shard/1 archive → dict(meta, input_ids, labels, seg_id)."""
    d = tg_load(path)
    if not isinstance(d, dict) or d.get("format") != _SHARD_FORMAT:
        raise TGArchiveError("不是 orv_shard/1 archive: %s" % (path,))
    arr = d["arrays"]
    return {"meta": d.get("meta", {}),
            "input_ids": arr.get("input_ids"),
            "labels": arr.get("labels"),
            "seg_id": arr.get("seg_id")}


def tg_shard_probe(path):
    """Cheap header-only probe (for v3_pretrain.probe_shard)."""
    insp = tg_inspect(path)
    md = insp.get("metadata") or {}
    if md.get("format") != _SHARD_FORMAT:
        raise TGArchiveError("不是 orv_shard/1 archive: %s" % (path,))
    return {"shape": [int(s) for s in md.get("shape", [])],
            "has_labels": bool(md.get("has_labels")),
            "has_seg": bool(md.get("has_seg"))}
