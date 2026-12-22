# -*- coding: utf-8 -*-
"""R52 / M1: `.TG` dual-mode general object serialization.

A `.TG` file is still a TG4 container (same magic/header/section table, so old
readers ignore the new sections and TGModel inference is unaffected).  Optional
sections:

* ``SEC_OBJ``    -- safe object graph: JSON manifest + raw numeric-array blobs.
                    NEVER imports/executes code.  Supports dict / OrderedDict /
                    list / tuple / None / bool / int / float / str / bytes /
                    numpy ndarray / ORV Tensor (saved as its ndarray value).
* ``SEC_PICKLE`` -- arbitrary Python object graph (pickle).  Must be loaded
                    explicitly with ``allow_objects=True`` (same trust boundary
                    as ``torch.load(weights_only=False)``).

Public API (also exported from ``tgai_go.train``):

    tg_save(path, obj, *, allow_objects=None, metadata=None)
    tg_load(path, *, weights_only=True, allow_objects=False, map_location=None)
    tg_inspect(path)

This module is a first implementation of the design in
``docs/TG_DUAL_MODE_GENERAL_OBJECT_20261222.md``.  It does not convert models to
HF/GGUF (separate work) and does not yet migrate ``ckpt.save_checkpoint``.
"""
import json
import os
import pickle
import struct
import sys
import time

import numpy as np

from .. import tg4

_OBJ_MAGIC = b"TGAR1\x00\x00\x00"
_HDR = struct.Struct("<Q")       # json length (u64)
_PLACEHOLDER_CFG = dict(
    n_layers=0, d_model=0, n_heads=0, head_dim=0, d_ff=0, vocab=0,
    max_seq=0, n_kv_heads=0, n_experts=0, n_activated=0, arch=0,
    weight_dtype=tg4.DT_FP32,
)
_SCALARS = (type(None), bool, int, float, str, bytes, bytearray)


class TGArchiveError(ValueError):
    """Corrupt/unsupported TGArchive content (never includes unpickled data)."""


def _is_tensor_like(x):
    """ORV Tensor (CPU/numpy-backed) or a torch Tensor: save only its value.

    Deliberately duck-typed by class name so this module does not import torch
    or create an import cycle with ``tgai_go.train``.
    """
    cls = type(x)
    if cls.__module__ == "numpy":
        return False
    if hasattr(x, "to_numpy") and hasattr(x, "requires_grad"):
        return True
    if cls.__name__ == "Tensor" and hasattr(x, "detach") and hasattr(x, "cpu"):
        return True
    return False


def _to_numpy(x):
    if hasattr(x, "to_numpy"):
        return np.array(x.to_numpy(), copy=True)
    return np.array(x.detach().cpu().numpy(), copy=True)


def _enc_value(x, active):
    """Encode one safe object.  Raises TypeError for unsupported/cyclic input."""
    t = type(x)
    if t in _SCALARS:
        if t is bytearray:
            return {"t": "bytes", "b64": bytes(x).hex()}
        if t is bytes:
            return {"t": "bytes", "b64": x.hex()}
        if t is float:
            # JSON has no NaN/Inf: keep IEEE bits
            return {"t": "float", "v": struct.pack("<d", x).hex()}
        return {"t": "scalar", "v": x}
    if t is np.ndarray or _is_tensor_like(x):
        arr = x if t is np.ndarray else _to_numpy(x)
        if arr.dtype.hasobject:
            raise TypeError("object dtype ndarray not allowed in safe mode")
        shape = list(arr.shape)
        # NOTE: np.ascontiguousarray() promotes 0-d arrays to shape (1,); keep scalars scalar.
        if arr.ndim:
            arr = np.ascontiguousarray(arr)
        n = int(arr.nbytes)
        return {"t": "array", "dtype": arr.dtype.str, "shape": shape,
                "nbytes": n, "raw": arr.tobytes(order="C")}
    # containers: check cycles via active id set
    oid = id(x)
    if oid in active:
        raise TypeError("cyclic container requires PKL (allow_objects=True)")
    if t is dict:
        active.add(oid)
        try:
            return {"t": "dict", "items": [[_enc_value(k, active), _enc_value(v, active)]
                                          for k, v in x.items()]}
        finally:
            active.discard(oid)
    if t is list:
        active.add(oid)
        try:
            return {"t": "list", "items": [_enc_value(v, active) for v in x]}
        finally:
            active.discard(oid)
    if t is tuple:
        active.add(oid)
        try:
            return {"t": "tuple", "items": [_enc_value(v, active) for v in x]}
        finally:
            active.discard(oid)
    try:
        from collections import OrderedDict
        if t is OrderedDict:
            active.add(oid)
            try:
                return {"t": "odict", "items": [[_enc_value(k, active), _enc_value(v, active)]
                                                for k, v in x.items()]}
            finally:
                active.discard(oid)
    except Exception:
        pass
    raise TypeError("safe TG object does not support type %s.%s (use PKL/allow_objects=True)"
                    % (getattr(t, "__module__", "?"), getattr(t, "__name__", "?")))


def _encode_safe(obj):
    """Return (manifest_dict, blob_bytes).  No pickle is used."""
    tree = _enc_value(obj, set())
    blob = bytearray()

    def freeze(node):
        typ = node["t"]
        if typ == "array":
            off = len(blob)
            blob.extend(node.pop("raw"))
            node["off"] = off
        elif typ in ("list", "tuple"):
            for ch in node["items"]:
                freeze(ch)
        elif typ in ("dict", "odict"):
            for k, v in node["items"]:
                freeze(k)
                freeze(v)

    freeze(tree)
    manifest = {
        "format": "tg_archive/1", "mode": "safe", "requires_objects": False,
        "root": tree, "blob_len": len(blob),
    }
    return manifest, bytes(blob)


def _dec_value(node, blob, memo):
    typ = node["t"]
    if typ == "scalar":
        return node["v"]
    if typ == "float":
        return struct.unpack("<d", bytes.fromhex(node["v"]))[0]
    if typ == "bytes":
        return bytes.fromhex(node["b64"])
    if typ == "array":
        off, nb = int(node["off"]), int(node["nbytes"])
        shape = tuple(int(s) for s in node["shape"])
        if off < 0 or nb < 0 or off + nb > len(blob):
            raise TGArchiveError("OBJ array out of bounds")
        if nb != int(np.prod(shape, dtype=np.int64)) * np.dtype(node["dtype"]).itemsize:
            raise TGArchiveError("OBJ array byte length mismatch")
        arr = np.frombuffer(blob, dtype=np.dtype(node["dtype"]), count=nb // np.dtype(node["dtype"]).itemsize,
                            offset=off).reshape(shape).copy()
        return arr
    if typ in ("list", "tuple"):
        vals = [_dec_value(ch, blob, memo) for ch in node["items"]]
        return vals if typ == "list" else tuple(vals)
    if typ in ("dict", "odict"):
        from collections import OrderedDict
        d = OrderedDict() if typ == "odict" else {}
        for k, v in node["items"]:
            d[_dec_value(k, blob, memo)] = _dec_value(v, blob, memo)
        return d
    raise TGArchiveError("unknown OBJ node type %r" % (typ,))


def _decode_safe(payload):
    if not payload.startswith(_OBJ_MAGIC):
        raise TGArchiveError("bad OBJ payload magic")
    if len(payload) < len(_OBJ_MAGIC) + _HDR.size:
        raise TGArchiveError("truncated OBJ payload")
    (jlen,) = _HDR.unpack_from(payload, len(_OBJ_MAGIC))
    js = len(_OBJ_MAGIC) + _HDR.size
    if jlen > 64 * 1024 * 1024 or js + jlen > len(payload):
        raise TGArchiveError("OBJ manifest length out of bounds")
    try:
        manifest = json.loads(payload[js:js + jlen].decode("utf-8"))
    except Exception as exc:
        raise TGArchiveError("OBJ manifest is not valid JSON: %r" % (exc,))
    blob = payload[js + jlen:]
    if manifest.get("format") != "tg_archive/1" or manifest.get("mode") != "safe":
        raise TGArchiveError("unsupported OBJ manifest")
    if int(manifest.get("blob_len", -1)) != len(blob):
        raise TGArchiveError("OBJ blob length mismatch")
    return _dec_value(manifest["root"], blob, {}), manifest


def _kind_of(obj):
    try:
        from collections import OrderedDict
        if isinstance(obj, (dict, OrderedDict)) and obj and all(isinstance(k, str) for k in obj):
            vals = list(obj.values())
            if any(isinstance(v, np.ndarray) or _is_tensor_like(v) for v in vals):
                return "state_dict"
    except Exception:
        pass
    return "object"


def _archive_section(path):
    """Return (exists, tg4.TG4) after opening + verifying TG4 header."""
    r = tg4.TG4(path)
    return r


def tg_save(path, obj, *, allow_objects=None, metadata=None):
    """Save an object into a `.TG` TG4 container (dual-mode general serialization).

    * ``allow_objects=None`` (default): pure tensor/primitive object trees go to
      the safe ``OBJ`` section; anything else automatically uses ``PKL`` and is
      marked ``requires_objects=True``.
    * ``allow_objects=False``: refuse objects that cannot be encoded safely.
    * ``allow_objects=True``: force the arbitrary-pickle path (same trust model
      as ``torch.save``; do not load with default settings).

    The resulting file is still a TG4 container: old TG4 readers ignore the new
    sections; TGAI GO model loading must only use ``weights_only=True`` paths.
    """
    if allow_objects is not None and not isinstance(allow_objects, bool):
        raise TypeError("allow_objects must be True/False/None")
    meta = {} if metadata is None else dict(metadata)
    if allow_objects is True:
        mode, pkl = "pickle", pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
        arc = {"kind": "tg_archive", "schema": 1, "mode": mode,
               "requires_objects": True, "kind_hint": _kind_of(obj), "metadata": meta,
               "python": sys.version.split()[0], "pickle_protocol": pickle.HIGHEST_PROTOCOL}
        extras = [(tg4.SEC_PICKLE, pkl)]
    else:
        try:
            manifest, blob = _encode_safe(obj)
        except TypeError:
            if allow_objects is False:
                raise
            pkl = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
            arc = {"kind": "tg_archive", "schema": 1, "mode": "pickle",
                   "requires_objects": True, "kind_hint": _kind_of(obj), "metadata": meta,
                   "python": sys.version.split()[0], "pickle_protocol": pickle.HIGHEST_PROTOCOL}
            extras = [(tg4.SEC_PICKLE, pkl)]
        else:
            payload = _OBJ_MAGIC + _HDR.pack(len(json.dumps(manifest, ensure_ascii=False).encode("utf-8"))) \
                + json.dumps(manifest, ensure_ascii=False).encode("utf-8") + blob
            arc = {"kind": "tg_archive", "schema": 1, "mode": "safe",
                   "requires_objects": False, "kind_hint": _kind_of(obj), "metadata": meta}
            extras = [(tg4.SEC_OBJ, payload)]
    tg4.write_tg4_stream(path, iter(()), _PLACEHOLDER_CFG, arc=arc, extra_sections=extras)
    return path


def tg_inspect(path):
    """Describe a `.TG` container without parsing object payloads or unpickling."""
    r = tg4.TG4(path)
    try:
        arc = r.json_section(tg4.SEC_ARC) or {}
        secs = []
        for typ, (off, ln) in sorted(r.sections.items()):
            secs.append({"type": int(typ), "name": tg4.SECNAME.get(typ, "SEC%d" % typ),
                         "offset": int(off), "length": int(ln)})
        return {
            "container": "TG4", "bytes": os.path.getsize(path),
            "is_tg_archive": arc.get("kind") == "tg_archive",
            "mode": arc.get("mode"),
            "requires_objects": bool(r.has_section(tg4.SEC_PICKLE)
                                      or arc.get("requires_objects", False)),
            "has_obj": bool(r.has_section(tg4.SEC_OBJ)),
            "has_pickle": bool(r.has_section(tg4.SEC_PICKLE)),
            "kind_hint": arc.get("kind_hint") or arc.get("kind"),
            "metadata": arc.get("metadata", {}),
            "n_tensors": len(r.names()),
            "sections": secs,
        }
    finally:
        r.close()


def tg_load(path, *, weights_only=True, allow_objects=False, map_location=None):
    """Load an object saved by :func:`tg_save`.

    Security: a container with ``SEC_PICKLE`` is **never unpickled** unless the
    caller passes ``allow_objects=True`` (and generally ``weights_only=False``).
    Defaults are safe (like ``torch.load(weights_only=True)``).
    """
    if allow_objects:
        weights_only = False
    r = tg4.TG4(path)
    try:
        arc = r.json_section(tg4.SEC_ARC) or {}
        if r.has_section(tg4.SEC_PICKLE):
            if not allow_objects:
                raise TypeError(
                    "该 .TG 含任意 Python 对象（PKL），默认安全加载拒绝反序列化；"
                    "确认可信后传 allow_objects=True（等价于 torch.load(weights_only=False)）")
            payload = r.raw_section(tg4.SEC_PICKLE)
            obj = pickle.loads(payload)
        elif r.has_section(tg4.SEC_OBJ):
            payload = r.raw_section(tg4.SEC_OBJ)
            obj, _manifest = _decode_safe(payload)
        else:
            if arc.get("kind") == "tg_archive":
                raise TGArchiveError("TG archive 缺 OBJ/PKL section")
            raise TGArchiveError("这是普通 TGModel/TG4 模型容器，不是 tg_save 对象归档；"
                                 "请用 tg4.TG4 / checkpoints.load_tg 读权重")
    finally:
        r.close()
    if map_location not in (None, "cpu", "cpu:0"):
        raise NotImplementedError("tg_load map_location 目前只支持 None/'cpu'（数组 saved on CPU）")
    return obj
