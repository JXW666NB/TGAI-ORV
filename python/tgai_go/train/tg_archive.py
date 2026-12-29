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

    tg_save(path, obj, *, allow_objects=None, metadata=None, optimizer=None,
            strict=False, extra_limitations=None)
    tg_load(path, *, weights_only=True, allow_objects=False, map_location=None)
    tg_inspect(path)

This module is a first implementation of the design in
``docs/TG_DUAL_MODE_GENERAL_OBJECT_20261222.md``.  It does not convert models to
HF/GGUF (separate work) and does not yet migrate ``ckpt.save_checkpoint``.
"""
import io
import json
import os
import pickle
import struct
import sys
import time
import warnings
import zlib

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

# Safety limits for the safe OBJ codec (R52/M1 hardening).  They bound
# recursion/Nodes/allocation from corrupt or hostile archives, and also stop
# users accidentally serialising giant trees through the JSON manifest path
# (PKL mode remains available explicitly via allow_objects=True).
_MAX_DEPTH = 64
_MAX_NODES = 2_000_000
_MAX_ARRAY_BYTES = 8 * 1024 ** 3       # single array: 8 GiB
_MAX_BLOB_BYTES = 32 * 1024 ** 3       # all arrays: 32 GiB
_MAX_MANIFEST_BYTES = 64 * 1024 * 1024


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
    # torch.Tensor and subclasses (nn.Parameter, buffers, ...)
    for c in cls.__mro__:
        if getattr(c, "__module__", "").startswith("torch") and \
                c.__name__ in ("Tensor", "Parameter"):
            return hasattr(x, "detach") and hasattr(x, "cpu")
    return False


def _is_bf16_tensor(x):
    """torch.bfloat16 has no numpy dtype; detect by dtype string (no torch import)."""
    return str(getattr(x, "dtype", "")) == "torch.bfloat16"


def _dtype_downgrade_note(path, frm="torch.bfloat16", to="float32"):
    """Structured limitation recorded in ARC.limitations for lossy conversions.

    bfloat16 -> float32 is **value-exact** (every bf16 value is representable in
    fp32) but loses the dtype tag / 16-bit storage identity because numpy has
    no bfloat16 dtype.  Recorded + warned, never silent.
    """
    return {"kind": "dtype_downgrade", "from": frm, "to": to, "path": path,
            "lossless": False,
            "note": "numpy 无 bfloat16 dtype；数值可精确表示为 float32，但 dtype 标签丢失"}


def _to_numpy(x):
    if hasattr(x, "to_numpy"):
        return np.array(x.to_numpy(), copy=True)
    t = x.detach().cpu()
    if _is_bf16_tensor(t):
        t = t.float()          # bf16 values are exactly representable in fp32
    return np.array(t.numpy(), copy=True)


def _child_key_path(path, key):
    return ("%s.%s" % (path, key)) if isinstance(key, str) else ("%s[%r]" % (path, key))


def _enc_value(x, active, depth=0, counter=None, memo=None, limitations=None, path="$"):
    """Encode one safe object.  Raises TypeError for unsupported/cyclic input.

    ``memo`` (id(obj) -> node id) makes **shared references** (and reference
    cycles) encodable: a repeated occurrence of the same object becomes
    ``{"t": "ref", "id": n}`` instead of a duplicated copy — matching
    torch.save, which keeps object identity/storage sharing
    (e.g. a tied weight referenced from two state_dict keys).

    ``limitations`` (optional list): receives structured dtype-downgrade notes
    (e.g. torch.bfloat16 -> float32) with the dotted ``path`` of the value.
    numpy scalars (np.float32/np.int64/np.bool_/...) are stored losslessly as
    ``{"t": "npscalar", ...}`` instead of falling back to pickle.
    """
    if depth > _MAX_DEPTH:
        raise ValueError("safe TG object 嵌套深度超过上限 %d（请改用 PKL/allow_objects=True）"
                         % _MAX_DEPTH)
    if counter is not None:
        counter[0] += 1
        if counter[0] > _MAX_NODES:
            raise ValueError("safe TG object 节点数超过上限 %d" % _MAX_NODES)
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
    if isinstance(x, np.generic):
        # numpy scalars (complex128/float16/int64/bool_/str_/...): keep exact
        # dtype + bits in safe mode (previously TypeError -> silent PKL fallback).
        arr = np.asarray(x)
        if arr.dtype.hasobject:
            raise TypeError("object dtype numpy scalar not allowed in safe mode。"
                            "修法：改存基础标量/ndarray，或用 allow_objects=True 走 PKL")
        return {"t": "npscalar", "dtype": arr.dtype.str, "raw": arr.tobytes().hex()}
    oid = id(x)
    if memo is not None and oid in memo:
        return {"t": "ref", "id": memo[oid]}

    def _nid(node):
        if memo is None:
            return node
        nid = len(memo)
        memo[oid] = nid
        node["id"] = nid
        return node

    if t is np.ndarray or _is_tensor_like(x):
        if limitations is not None and t is not np.ndarray and _is_bf16_tensor(x):
            limitations.append(_dtype_downgrade_note(path))
        arr = x if t is np.ndarray else _to_numpy(x)
        if arr.dtype.hasobject:
            raise TypeError("object dtype ndarray not allowed in safe mode")
        shape = list(arr.shape)
        # NOTE: np.ascontiguousarray() promotes 0-d arrays to shape (1,); keep scalars scalar.
        if arr.ndim:
            arr = np.ascontiguousarray(arr)
        n = int(arr.nbytes)
        if n > _MAX_ARRAY_BYTES:
            raise ValueError("safe TG array 过大：%d bytes > 上限 %d" % (n, _MAX_ARRAY_BYTES))
        return _nid({"t": "array", "dtype": arr.dtype.str, "shape": shape,
                     "nbytes": n, "raw": arr.tobytes(order="C")})
    # containers: check cycles via active id set
    if oid in active:
        raise TypeError("cyclic container requires PKL (allow_objects=True)")
    if t is dict:
        active.add(oid)
        try:
            node = _nid({"t": "dict", "items": []})
            for k, v in x.items():
                kp = _child_key_path(path, k)
                node["items"].append([_enc_value(k, active, depth + 1, counter, memo,
                                                  limitations, kp),
                                      _enc_value(v, active, depth + 1, counter, memo,
                                                 limitations, kp)])
            return node
        finally:
            active.discard(oid)
    if t is list:
        active.add(oid)
        try:
            node = _nid({"t": "list", "items": []})
            for i, v in enumerate(x):
                node["items"].append(_enc_value(v, active, depth + 1, counter, memo,
                                                limitations, "%s[%d]" % (path, i)))
            return node
        finally:
            active.discard(oid)
    if t is tuple:
        active.add(oid)
        try:
            node = _nid({"t": "tuple", "items": []})
            for i, v in enumerate(x):
                node["items"].append(_enc_value(v, active, depth + 1, counter, memo,
                                                limitations, "%s[%d]" % (path, i)))
            return node
        finally:
            active.discard(oid)
    try:
        from collections import OrderedDict
        if t is OrderedDict:
            active.add(oid)
            try:
                node = _nid({"t": "odict", "items": []})
                for k, v in x.items():
                    kp = _child_key_path(path, k)
                    node["items"].append([_enc_value(k, active, depth + 1, counter, memo,
                                                      limitations, kp),
                                          _enc_value(v, active, depth + 1, counter, memo,
                                                     limitations, kp)])
                return node
            finally:
                active.discard(oid)
    except Exception:
        pass
    raise TypeError("safe TG object does not support type %s.%s (use PKL/allow_objects=True)"
                    % (getattr(t, "__module__", "?"), getattr(t, "__name__", "?")))


def _encode_safe(obj, limitations=None, path="$"):
    """Return (manifest_dict, blob_bytes).  No pickle is used."""
    tree = _enc_value(obj, set(), 0, [0], {}, limitations, path)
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
    if len(blob) > _MAX_BLOB_BYTES:
        raise ValueError("safe TG blob 总大小 %d > 上限 %d" % (len(blob), _MAX_BLOB_BYTES))
    manifest = {
        "format": "tg_archive/1", "mode": "safe", "requires_objects": False,
        "root": tree, "blob_len": len(blob),
    }
    return manifest, bytes(blob)


def _dec_value(node, blob, memo, depth=0, counter=None, view=False):
    if depth > _MAX_DEPTH:
        raise TGArchiveError("OBJ 嵌套深度超过上限 %d" % _MAX_DEPTH)
    if counter is not None:
        counter[0] += 1
        if counter[0] > _MAX_NODES:
            raise TGArchiveError("OBJ 节点数超过上限 %d" % _MAX_NODES)
    if not isinstance(node, dict) or "t" not in node:
        raise TGArchiveError("malformed OBJ node")
    typ = node["t"]
    if typ == "ref":
        nid = node.get("id")
        if nid is None or nid not in memo:
            raise TGArchiveError("OBJ dangling ref %r" % (nid,))
        return memo[nid]
    if typ == "scalar":
        return node["v"]
    if typ == "float":
        return struct.unpack("<d", bytes.fromhex(node["v"]))[0]
    if typ == "bytes":
        return bytes.fromhex(node["b64"])
    if typ == "npscalar":
        try:
            dt = np.dtype(node["dtype"])
            raw = bytes.fromhex(node["raw"])
        except (KeyError, TypeError, ValueError) as exc:
            raise TGArchiveError("malformed npscalar node: %s。修法：重新生成归档（OBJ 数据损坏）" % (exc,))
        if dt.hasobject or len(raw) != dt.itemsize:
            raise TGArchiveError("OBJ npscalar dtype/byte length invalid。修法：重新生成归档（OBJ 数据损坏）")
        return np.frombuffer(raw, dtype=dt, count=1)[0]
    if typ == "array":
        off, nb = int(node["off"]), int(node["nbytes"])
        shape = tuple(int(s) for s in node["shape"])
        if nb < 0 or nb > _MAX_ARRAY_BYTES:
            raise TGArchiveError("OBJ array size out of bounds: %d" % nb)
        if off < 0 or nb < 0 or off + nb > len(blob):
            raise TGArchiveError("OBJ array out of bounds")
        if len(shape) > 16 or any(s < 0 for s in shape):
            raise TGArchiveError("OBJ array shape invalid")
        prod = 1
        for s in shape:
            prod *= s
            if prod * max(1, np.dtype(node["dtype"]).itemsize) > _MAX_ARRAY_BYTES:
                raise TGArchiveError("OBJ array shape too large")
        if nb != prod * np.dtype(node["dtype"]).itemsize:
            raise TGArchiveError("OBJ array byte length mismatch")
        arr = np.frombuffer(blob, dtype=np.dtype(node["dtype"]),
                            count=nb // np.dtype(node["dtype"]).itemsize,
                            offset=off).reshape(shape)
        if not view:
            arr = arr.copy()
        if "id" in node:
            memo[int(node["id"])] = arr
        return arr
    if typ == "list":
        out = []
        if "id" in node:
            memo[int(node["id"])] = out
        for ch in node["items"]:
            out.append(_dec_value(ch, blob, memo, depth + 1, counter, view=view))
        return out
    if typ == "tuple":
        vals = [_dec_value(ch, blob, memo, depth + 1, counter, view=view)
                for ch in node["items"]]
        out = tuple(vals)
        if "id" in node:
            memo[int(node["id"])] = out
        return out
    if typ in ("dict", "odict"):
        from collections import OrderedDict
        d = OrderedDict() if typ == "odict" else {}
        if "id" in node:
            memo[int(node["id"])] = d
        for k, v in node["items"]:
            d[_dec_value(k, blob, memo, depth + 1, counter, view=view)] = _dec_value(
                v, blob, memo, depth + 1, counter, view=view)
        return d
    raise TGArchiveError("unknown OBJ node type %r" % (typ,))


def _decode_safe(payload):
    if not payload.startswith(_OBJ_MAGIC):
        raise TGArchiveError("bad OBJ payload magic")
    if len(payload) < len(_OBJ_MAGIC) + _HDR.size:
        raise TGArchiveError("truncated OBJ payload")
    (jlen,) = _HDR.unpack_from(payload, len(_OBJ_MAGIC))
    js = len(_OBJ_MAGIC) + _HDR.size
    if jlen > _MAX_MANIFEST_BYTES or js + jlen > len(payload):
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
    try:
        return _dec_value(manifest["root"], blob, {}, 0, [0]), manifest
    except TGArchiveError:
        raise
    except (KeyError, TypeError, ValueError, OverflowError, RecursionError) as exc:
        raise TGArchiveError("malformed OBJ manifest: %s: %s"
                             % (type(exc).__name__, str(exc)[:160]))


def _decode_safe_view(r):
    """mmap=True 解码：数组是 mmap 上的**只读视图**（不 copy；由调用方持有返回值保活）。"""
    r.verify_section(tg4.SEC_OBJ)
    off, ln = r.sections[tg4.SEC_OBJ]
    sec = memoryview(r._m)[off:off + ln]
    if bytes(sec[:len(_OBJ_MAGIC)]) != _OBJ_MAGIC:
        raise TGArchiveError("bad OBJ payload magic")
    js = len(_OBJ_MAGIC) + _HDR.size
    if len(sec) < js:
        raise TGArchiveError("truncated OBJ payload")
    (jlen,) = _HDR.unpack_from(sec, len(_OBJ_MAGIC))
    if jlen > _MAX_MANIFEST_BYTES or js + jlen > len(sec):
        raise TGArchiveError("OBJ manifest length out of bounds")
    manifest = json.loads(bytes(sec[js:js + jlen]).decode("utf-8"))
    blob = sec[js + jlen:]
    if manifest.get("format") != "tg_archive/1" or manifest.get("mode") != "safe":
        raise TGArchiveError("unsupported OBJ manifest")
    if int(manifest.get("blob_len", -1)) != len(blob):
        raise TGArchiveError("OBJ blob length mismatch")
    try:
        return _dec_value(manifest["root"], blob, {}, 0, [0], view=True)
    except TGArchiveError:
        raise
    except (KeyError, TypeError, ValueError, OverflowError, RecursionError) as exc:
        raise TGArchiveError("malformed OBJ manifest: %s: %s"
                             % (type(exc).__name__, str(exc)[:160]))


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


def _fmt_limitations(lims, n=4):
    parts = []
    for x in lims[:n]:
        if isinstance(x, dict):
            parts.append("%s:%s->%s" % (x.get("path", "?"), x.get("from", "?"),
                                        x.get("to", "?")))
        else:
            parts.append(str(x))
    if len(lims) > n:
        parts.append("...")
    return ", ".join(parts)


def tg_save(path, obj, *, allow_objects=None, metadata=None, optimizer=None,
            strict=False, extra_limitations=None):
    """Save an object into a `.TG` TG4 container (dual-mode general serialization).

    * ``allow_objects=None`` (default): pure tensor/primitive object trees go to
      the safe ``OBJ`` section; anything else automatically uses ``PKL`` and is
      marked ``requires_objects=True`` **with a UserWarning + ARC.auto_pickle
      marker** (never silent).
    * ``allow_objects=False``: refuse objects that cannot be encoded safely.
    * ``allow_objects=True``: force the arbitrary-pickle path (same trust model
      as ``torch.save``; do not load with default settings).
    * ``strict=True``: refuse lossy dtype downgrades (torch.bfloat16 -> fp32)
      and refuse automatic PKL fallback; raises TypeError before writing.
      Explicit ``allow_objects=True`` is still honoured (caller asked for it).
    * ``extra_limitations``: optional list of caller-known limitation dicts to
      record in ARC.limitations (used by ``tg_pt.pt_to_tg`` for bf16 tensors
      converted before reaching tg_save).

    numpy scalars (np.float32/np.int64/np.bool_/...) and 0-d arrays are encoded
    losslessly in safe mode; torch.bfloat16 tensors are converted to float32
    (values exact) and recorded in ``ARC["limitations"]`` + a UserWarning.
    Read them back with ``tg_inspect(path)["limitations"]``.

    The resulting file is still a TG4 container: old TG4 readers ignore the new
    sections; TGAI GO model loading must only use ``weights_only=True`` paths.

    ``optimizer=``: optional optimizer state (dict of arrays/scalars, safe OBJ
    encoded) written into the ``SEC_OPT`` section of the same file.  Read it
    back with ``tg_load(path, with_optimizer=True) -> (obj, opt_state)``.
    """
    if allow_objects is not None and not isinstance(allow_objects, bool):
        raise TypeError("allow_objects must be True/False/None")
    meta = {} if metadata is None else dict(metadata)
    limitations = list(extra_limitations or [])
    if strict and limitations:
        raise TypeError("tg_save(strict=True): 调用方已声明 %d 处 limitations（%s）；"
                        "拒绝写出不完全保真的归档。修法：改用可无损表示的 dtype，或关闭 strict 并读取 ARC.limitations"
                        % (len(limitations), _fmt_limitations(limitations)))
    if allow_objects is True:
        mode, pkl = "pickle", pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
        arc = {"kind": "tg_archive", "schema": 1, "mode": mode,
               "requires_objects": True, "kind_hint": _kind_of(obj), "metadata": meta,
               "python": sys.version.split()[0], "pickle_protocol": pickle.HIGHEST_PROTOCOL}
        extras = [(tg4.SEC_PICKLE, pkl)]
    else:
        own_lims = []
        try:
            manifest, blob = _encode_safe(obj, limitations=own_lims)
        except TypeError as exc:
            if allow_objects is False:
                raise
            if strict:
                raise TypeError(
                    "tg_save(strict=True): 对象无法经 safe OBJ 编码（%s）；拒绝自动降级为 PKL。"
                    "修法：改用 tensor/ndarray/基础容器/标量，或显式传 allow_objects=True"
                    % (exc,)) from exc
            warnings.warn(
                "tg_save: 对象含 safe OBJ 不支持的类型（%s），已自动降级为 PKL"
                "（requires_objects=True，需 tg_load(..., allow_objects=True) 才能读取）。"
                "传 strict=True 可禁止自动降级，传 allow_objects=False 可显式报错"
                % (exc,), UserWarning, stacklevel=2)
            pkl = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
            arc = {"kind": "tg_archive", "schema": 1, "mode": "pickle",
                   "requires_objects": True, "kind_hint": _kind_of(obj), "metadata": meta,
                   "python": sys.version.split()[0], "pickle_protocol": pickle.HIGHEST_PROTOCOL,
                   "auto_pickle": True, "fallback_reason": str(exc)[:300]}
            extras = [(tg4.SEC_PICKLE, pkl)]
        else:
            if own_lims:
                if strict:
                    raise TypeError(
                        "tg_save(strict=True): 检测到 %d 处 dtype 降级（%s）；拒绝静默丢失 "
                        "dtype 标签。修法：改用可无损表示的 dtype，或 strict=False 并读取 "
                        "ARC.limitations" % (len(own_lims), _fmt_limitations(own_lims)))
                warnings.warn(
                    "tg_save: %d 处 dtype 降级（torch.bfloat16 -> float32；数值精确但 dtype "
                    "标签丢失）：%s。已写入 ARC.limitations；strict=True 可拒绝"
                    % (len(own_lims), _fmt_limitations(own_lims)),
                    UserWarning, stacklevel=2)
                limitations.extend(own_lims)
            js_bytes = json.dumps(manifest, ensure_ascii=False).encode("utf-8")
            if len(js_bytes) > _MAX_MANIFEST_BYTES:
                raise ValueError("safe TG manifest 过大：%d > 上限 %d"
                                 % (len(js_bytes), _MAX_MANIFEST_BYTES))
            payload = _OBJ_MAGIC + _HDR.pack(len(js_bytes)) + js_bytes + blob
            arc = {"kind": "tg_archive", "schema": 1, "mode": "safe",
                   "requires_objects": False, "kind_hint": _kind_of(obj), "metadata": meta}
            extras = [(tg4.SEC_OBJ, payload)]
    opt_payload = None
    if optimizer is not None:
        opt_lims = []
        try:
            _m2, _b2 = _encode_safe(optimizer, limitations=opt_lims, path="$.optimizer")
        except TypeError as exc:
            raise TypeError("tg_save(optimizer=...) 需为 safe 可编码对象"
                            "（dict/ndarray/标量…）：%s" % (exc,))
        if opt_lims:
            if strict:
                raise TypeError(
                    "tg_save(strict=True): optimizer 含 %d 处 dtype 降级（%s）；拒绝写出。"
                    "修法：改用可无损 dtype，或关闭 strict 并读取 ARC.limitations"
                    % (len(opt_lims), _fmt_limitations(opt_lims)))
            warnings.warn(
                "tg_save: optimizer 含 %d 处 dtype 降级（torch.bfloat16 -> float32）：%s。"
                "已写入 ARC.limitations；strict=True 可拒绝"
                % (len(opt_lims), _fmt_limitations(opt_lims)),
                UserWarning, stacklevel=2)
            limitations.extend(opt_lims)
        _js2 = json.dumps(_m2, ensure_ascii=False).encode("utf-8")
        if len(_js2) > _MAX_MANIFEST_BYTES:
            raise ValueError("optimizer manifest 过大：%d > 上限 %d"
                             % (len(_js2), _MAX_MANIFEST_BYTES))
        opt_payload = _OBJ_MAGIC + _HDR.pack(len(_js2)) + _js2 + _b2
        arc["has_optimizer"] = True
    if limitations:
        arc["limitations"] = limitations
    if hasattr(path, "write") and hasattr(path, "seek"):
        # torch.save(obj, f) 风格：file-like 直接写（不能 .tmp 原子替换）
        tg4.write_tg4_stream(path, iter(()), _PLACEHOLDER_CFG, arc=arc,
                             extra_sections=extras, opt=opt_payload)
        return path
    # 原子写（同 torch/V2.7 `_atomic_save` 习惯）：先写 .tmp 再 os.replace
    out_path = str(path) + ".tmp"
    try:
        tg4.write_tg4_stream(out_path, iter(()), _PLACEHOLDER_CFG, arc=arc,
                             extra_sections=extras, opt=opt_payload)
        os.replace(out_path, str(path))
    except BaseException:
        try:
            if os.path.exists(out_path):
                os.remove(out_path)
        except OSError:
            pass
        raise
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
            "has_optimizer": bool(r.has_section(tg4.SEC_OPT)),
            "kind_hint": arc.get("kind_hint") or arc.get("kind"),
            "metadata": arc.get("metadata", {}),
            "limitations": list(arc.get("limitations") or [])
                           if isinstance(arc.get("limitations"), list) else [],
            "auto_pickle": bool(arc.get("auto_pickle", False)),
            "fallback_reason": arc.get("fallback_reason"),
            "n_tensors": len(r.names()),
            "sections": secs,
        }
    finally:
        r.close()


def _apply_map_location(obj, map_location):
    """torch-like map_location for tg_load: None/'cpu' -> unchanged; 'cuda' -> ORV CUDA tensors.

    Arrays are converted to ORV `Tensor(device="cuda")` (a leaf: requires_grad=False,
    same as torch.load); containers are walked recursively.
    """
    if map_location in (None, "cpu", "cpu:0"):
        return obj
    if isinstance(map_location, dict):
        # torch 兼容 dict 形式（storage -> location）；这里没有 storage 标签，统一取目标 device
        for v in map_location.values():
            if v not in (None, "cpu", "cpu:0"):
                return _apply_map_location(obj, v)
        return obj
    if callable(map_location):
        # torch.load 兼容：map_location(storage_like, location) -> ndarray | device-str | None
        def _mvc(x):
            if isinstance(x, np.ndarray):
                got = map_location(x, "cpu")
                if got is None:
                    return x
                if isinstance(got, np.ndarray):
                    return got
                return _apply_map_location(x, got)
            if isinstance(x, dict):
                return {k: _mvc(v) for k, v in x.items()}
            if isinstance(x, list):
                return [_mvc(v) for v in x]
            if isinstance(x, tuple):
                return tuple(_mvc(v) for v in x)
            return x
        return _mvc(obj)
    dev = str(map_location)
    if not dev.startswith("cuda"):
        raise NotImplementedError(
            "tg_load map_location 只支持 None/'cpu'/'cuda'（收到 %r）" % (map_location,))
    import tgai_go.train as _T

    def mv(x):
        if isinstance(x, np.ndarray):
            a = x if x.flags.c_contiguous else np.ascontiguousarray(x)
            return _T.tensor(a, device="cuda")
        if isinstance(x, dict):
            return {k: mv(v) for k, v in x.items()}
        if isinstance(x, list):
            return [mv(v) for v in x]
        if isinstance(x, tuple):
            return tuple(mv(v) for v in x)
        return x

    return mv(obj)


def tg_load(path, *, weights_only=True, allow_objects=False, map_location=None,
            with_optimizer=False, mmap=False):
    """Load an object saved by :func:`tg_save`.

    Security: a container with ``SEC_PICKLE`` is **never unpickled** unless the
    caller passes ``allow_objects=True`` (and generally ``weights_only=False``).
    Defaults are safe (like ``torch.load(weights_only=True)``).
    """
    if allow_objects:
        weights_only = False
    if not isinstance(path, (str, os.PathLike)):
        # file-like 读：TG4 的 mmap 需要真 fileno → 先落临时文件
        import tempfile
        data = path.read()
        tf = tempfile.NamedTemporaryFile(delete=False, suffix=".tg")
        try:
            tf.write(data)
            tf.close()
            return tg_load(tf.name, weights_only=weights_only,
                           allow_objects=allow_objects,
                           map_location=map_location,
                           with_optimizer=with_optimizer, mmap=mmap)
        finally:
            try:
                os.remove(tf.name)
            except OSError:
                pass
    r = tg4.TG4(path)
    opt_payload = None
    keep_r = False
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
            if mmap:
                obj = _decode_safe_view(r)        # arrays are mmap views (no copy)
                keep_r = True
            else:
                payload = r.raw_section(tg4.SEC_OBJ)
                obj, _manifest = _decode_safe(payload)
        else:
            if arc.get("kind") == "tg_archive":
                raise TGArchiveError("TG archive 缺 OBJ/PKL section")
            raise TGArchiveError("这是普通 TGModel/TG4 模型容器，不是 tg_save 对象归档；"
                                 "请用 tg4.TG4 / checkpoints.load_tg 读权重")
        if with_optimizer and r.has_section(tg4.SEC_OPT):
            opt_payload = r.raw_section(tg4.SEC_OPT)
    finally:
        if not keep_r:
            r.close()
    obj = _apply_map_location(obj, map_location)
    if not with_optimizer:
        return obj
    if opt_payload is None:
        return obj, None
    if opt_payload.startswith(_OBJ_MAGIC):
        opt_obj = _decode_safe(opt_payload)[0]
    else:
        opt_obj = json.loads(opt_payload.decode("utf-8"))
    return obj, _apply_map_location(opt_obj, map_location)


_MODEL_FORMAT = "orv_model/1"


def tg_save_model(path, module, *, config=None, metadata=None):
    """Save an ORV nn.Module as a **safe** .TG model archive.

    Stores ``{"format": "orv_model/1", "class", "config", "state_dict"}``
    (state_dict is numpy arrays, no pickle).  Reload with
    ``tg_load_model(path, model=fresh_model)`` or get the dict back.
    For a pickled whole-object roundtrip (torch.save(model) style) use
    ``tg_save(path, module)`` — it auto-falls back to PKL and loads with
    ``tg_load(path, allow_objects=True)``.
    """
    if not hasattr(module, "state_dict"):
        raise TypeError("tg_save_model 需要带 state_dict() 的模块对象")
    sd = {str(k): np.asarray(v) for k, v in module.state_dict().items()}
    cls = type(module)
    obj = {"format": _MODEL_FORMAT,
           "class": "%s.%s" % (cls.__module__, cls.__qualname__),
           "config": config,
           "state_dict": sd}
    meta = {"format": _MODEL_FORMAT, "n_params": len(sd)}
    if metadata:
        meta.update(dict(metadata))
    tg_save(path, obj, metadata=meta)
    return path


def tg_load_model(path, *, model=None, strict=True, map_location=None):
    """Load a model archive written by `tg_save_model`.

    ``model=None`` -> returns the dict (``class`` / ``config`` / ``state_dict``).
    ``model=<ORV Module>`` -> loads the state dict into it and returns it.
    """
    obj = tg_load(path, map_location=map_location)
    if not isinstance(obj, dict) or obj.get("format") != _MODEL_FORMAT:
        raise TGArchiveError("不是 tg_save_model 的 model archive（format=%r）"
                             % (obj.get("format") if isinstance(obj, dict)
                                else type(obj).__name__,))
    if model is None:
        return obj
    sd = obj["state_dict"]
    if strict:
        model.load_state_dict(sd)
    else:
        cur = model.state_dict()
        model.load_state_dict({k: sd[k] for k in cur if k in sd})
    return model


# --------------------------------------------------------------------------
# Checkpoint-directory archive: one .TG file for a whole V3-style ckpt dir
# --------------------------------------------------------------------------
# V3 `v3_pretrain.save_run` writes a directory: params/*.npy + opt/** + json.
# The helpers below pack that directory into ONE `.TG` (safe OBJ, no pickle) so
# a checkpoint can be copied/locked as a single file (like a single `.pt`),
# and unpack it back to an equivalent directory.
_CKPT_FORMAT = "orv_checkpoint_dir/1"


def _safe_out_path(root, rel):
    """Validate an archive-relative path and return an absolute path under root.

    Rejects absolute paths (POSIX/Windows), drive/UNC prefixes, NUL bytes,
    empty/'.'/'..' segments, and both '/' and '\\' separators so a malicious
    checkpoint archive cannot write outside ``out_dir`` (path traversal).
    """
    if not isinstance(rel, str) or not rel or "\x00" in rel:
        raise TGArchiveError("checkpoint archive 里有非法路径 %r" % (rel,))
    norm = rel.replace("\\", "/")
    if os.path.isabs(rel) or os.path.isabs(norm):
        raise TGArchiveError("checkpoint archive 里有非法路径 %r" % (rel,))
    # Windows drive-relative ("C:foo") or UNC/POSIX rooted paths
    if norm.startswith("/") or (len(norm) >= 2 and norm[1] == ":"):
        raise TGArchiveError("checkpoint archive 里有非法路径 %r" % (rel,))
    parts = norm.split("/")
    if any(p in ("", ".", "..") for p in parts):
        raise TGArchiveError("checkpoint archive 里有非法路径 %r" % (rel,))
    root_abs = os.path.abspath(str(root))
    p = os.path.abspath(os.path.join(root_abs, *parts))
    try:
        common = os.path.commonpath([root_abs, p])
    except ValueError:
        raise TGArchiveError("checkpoint archive 里有非法路径 %r" % (rel,))
    if common != root_abs:
        raise TGArchiveError("checkpoint archive 里有非法路径 %r" % (rel,))
    return p


def tg_pack_checkpoint(path, ckpt_dir, *, metadata=None):
    """Pack a V3-style checkpoint directory into ONE `.TG` (safe OBJ, no pickle).

    * ``*.npy``   -> decoded as ndarray and stored natively by the safe codec
    * ``*.json``  -> parsed to plain Python objects (so tg_load is inspectable)
    * everything else (``t.txt``, ``dtype.txt``, raw blobs) -> stored as bytes

    Returns ``path``.  ``tg_unpack_checkpoint`` restores an equivalent directory.
    """
    root = os.path.abspath(ckpt_dir)
    if not os.path.isdir(root):
        raise TGArchiveError("tg_pack_checkpoint: 不是目录 %r" % (ckpt_dir,))
    arrays, jsons, blobs = {}, {}, {}
    for dp, _dn, fns in os.walk(root):
        for fn in fns:
            p = os.path.join(dp, fn)
            rel = os.path.relpath(p, root).replace(os.sep, "/")
            with open(p, "rb") as f:
                raw = f.read()
            if fn.endswith(".npy"):
                arrays[rel] = np.load(io.BytesIO(raw), allow_pickle=False)
            elif fn.endswith(".json"):
                try:
                    jsons[rel] = json.loads(raw.decode("utf-8"))
                except Exception:
                    blobs[rel] = raw
            else:
                blobs[rel] = raw
    obj = {"format": _CKPT_FORMAT, "arrays": arrays, "json": jsons, "blobs": blobs}
    meta = {"format": _CKPT_FORMAT, "n_arrays": len(arrays),
            "n_json": len(jsons), "n_blobs": len(blobs),
            "n_files": len(arrays) + len(jsons) + len(blobs)}
    if metadata:
        meta.update(dict(metadata))
    tg_save(path, obj, metadata=meta)
    return path


def tg_load_checkpoint(path, out_dir=None):
    """Load (and optionally materialize) a checkpoint packed by tg_pack_checkpoint.

    Returns the decrypted dict: ``{"format", "arrays", "json", "blobs"}``.
    If ``out_dir`` is given, writes an equivalent directory there.
    """
    obj = tg_load(path)
    if not isinstance(obj, dict) or obj.get("format") != _CKPT_FORMAT:
        raise TGArchiveError("不是 checkpoint archive（format=%r）"
                             % (obj.get("format") if isinstance(obj, dict) else type(obj).__name__,))
    if out_dir is not None:
        root = os.path.abspath(out_dir)
        os.makedirs(root, exist_ok=True)
        for rel, arr in obj["arrays"].items():
            p = _safe_out_path(root, rel)
            os.makedirs(os.path.dirname(p), exist_ok=True)
            np.save(p, arr)
        for rel, v in obj["json"].items():
            p = _safe_out_path(root, rel)
            os.makedirs(os.path.dirname(p), exist_ok=True)
            with open(p, "w", encoding="utf-8") as f:
                json.dump(v, f, ensure_ascii=False)
        for rel, b in obj["blobs"].items():
            p = _safe_out_path(root, rel)
            os.makedirs(os.path.dirname(p), exist_ok=True)
            with open(p, "wb") as f:
                f.write(b)
    return obj


# --------------------------------------------------------------------------
# Streaming checkpoint pack: 1.5B checkpoints are ~12 GB — never hold all in RAM
# --------------------------------------------------------------------------
def _ckpt_walk(root):
    out = []
    for dp, _dn, fns in os.walk(root):
        for fn in fns:
            p = os.path.join(dp, fn)
            out.append((os.path.relpath(p, root).replace(os.sep, "/"), p, fn))
    out.sort()
    return out


def _arr_node(dtype_str, shape, nbytes, off):
    return {"t": "array", "dtype": dtype_str, "shape": list(shape),
            "nbytes": int(nbytes), "off": int(off)}


def tg_pack_checkpoint_stream(path, ckpt_dir, *, metadata=None):
    """Memory-bounded `tg_pack_checkpoint` (same `.TG` TGArchive/safe layout).

    `.npy` files are read via ``np.load(mmap_mode="r")`` so only ONE array's
    payload is in memory at a time; the blob bytes are streamed straight from
    the source files into the output.  The manifest is built from npy header
    metadata only (dtype/shape/offset).  Read back with
    ``tg_unpack_checkpoint_stream`` (also bounded) or the normal tg_load for
    small files.
    """
    root = os.path.abspath(ckpt_dir)
    if not os.path.isdir(root):
        raise TGArchiveError("tg_pack_checkpoint_stream: 不是目录 %r" % (ckpt_dir,))
    files = _ckpt_walk(root)
    plan = []            # (kind, rel, payload-src)
    cursor = 0
    array_items, json_items, blob_items = [], [], []
    n_arrays = n_json = n_blobs = 0
    for rel, p, fn in files:
        if fn.endswith(".npy"):
            mm = np.load(p, mmap_mode="r")
            if isinstance(mm, np.memmap) and mm.flags.c_contiguous:
                dt, shp, nb = mm.dtype.str, list(mm.shape), int(mm.nbytes)
                data_off = int(mm.offset)
            else:  # Fortran order / exotic -> materialize one array (rare)
                import tempfile as _tf
                arr = np.ascontiguousarray(np.load(p, allow_pickle=False))
                dt, shp, nb = arr.dtype.str, list(arr.shape), int(arr.nbytes)
                tmp = _tf.NamedTemporaryFile(delete=False, suffix=".npy")
                tmp.write(arr.tobytes(order="C"))
                tmp.close()
                data_off = 0
                p = tmp.name
            node = _arr_node(dt, shp, nb, cursor)
            array_items.append([{"t": "scalar", "v": rel}, node])
            plan.append(("file", p, data_off, nb))
            cursor += nb
            n_arrays += 1
        elif fn.endswith(".json"):
            try:
                with open(p, "r", encoding="utf-8") as f:
                    v = json.load(f)
            except Exception:
                with open(p, "rb") as f:
                    raw = f.read()
                blob_items.append([{"t": "scalar", "v": rel},
                                   {"t": "bytes", "b64": raw.hex()}])
                n_blobs += 1
            else:
                json_items.append([{"t": "scalar", "v": rel},
                                   _enc_value(v, set(), 0, None)])
                n_json += 1
        else:
            with open(p, "rb") as f:
                raw = f.read()
            blob_items.append([{"t": "scalar", "v": rel},
                               {"t": "bytes", "b64": raw.hex()}])
            n_blobs += 1
    root_node = {"t": "dict", "items": [
        [{"t": "scalar", "v": "format"}, {"t": "scalar", "v": _CKPT_FORMAT}],
        [{"t": "scalar", "v": "arrays"}, {"t": "dict", "items": array_items}],
        [{"t": "scalar", "v": "json"}, {"t": "dict", "items": json_items}],
        [{"t": "scalar", "v": "blobs"}, {"t": "dict", "items": blob_items}],
    ]}
    manifest = {"format": "tg_archive/1", "mode": "safe",
                "requires_objects": False, "root": root_node,
                "blob_len": int(cursor)}
    meta = {"format": _CKPT_FORMAT, "n_arrays": n_arrays,
            "n_json": n_json, "n_blobs": n_blobs,
            "n_files": n_arrays + n_json + n_blobs, "streamed": True}
    if metadata:
        meta.update(dict(metadata))
    arc = {"kind": "tg_archive", "schema": 1, "mode": "safe",
           "requires_objects": False, "kind_hint": "object",
           "metadata": meta}
    _write_tg4_obj_stream(path, manifest, arc, plan)
    return path


def _write_tg4_obj_stream(path, manifest, arc, plan):
    """Write a TG4 container whose only large section is SEC_OBJ (streamed)."""
    js = json.dumps(manifest, ensure_ascii=False).encode("utf-8")
    if len(js) > _MAX_MANIFEST_BYTES:
        raise ValueError("safe TG manifest 过大：%d > 上限 %d"
                         % (len(js), _MAX_MANIFEST_BYTES))
    arc_b = json.dumps(arc, ensure_ascii=False).encode("utf-8")
    nam = tg4._pack_nam([])
    entries = []
    with open(path, "wb") as f:
        f.write(b"\x00" * tg4.HEADER_BYTES)
        pos = tg4.HEADER_BYTES
        entries.append((tg4.SEC_WGT, 0, pos, 0, tg4.ALIGN, 0))
        for typ, data in ((tg4.SEC_NAM, nam), (tg4.SEC_ARC, arc_b)):
            pad = (-pos) % tg4.ALIGN
            if pad:
                f.write(b"\x00" * pad)
                pos += pad
            entries.append((typ, 0, pos, len(data), tg4.ALIGN,
                            zlib.crc32(data) & 0xffffffff))
            f.write(data)
            pos += len(data)
        pad = (-pos) % tg4.ALIGN
        if pad:
            f.write(b"\x00" * pad)
            pos += pad
        obj_off = pos
        obj_crc = 0
        f.write(_OBJ_MAGIC)
        obj_crc = zlib.crc32(_OBJ_MAGIC, obj_crc)
        f.write(_HDR.pack(len(js)))
        obj_crc = zlib.crc32(_HDR.pack(len(js)), obj_crc)
        f.write(js)
        obj_crc = zlib.crc32(js, obj_crc)
        pos += len(_OBJ_MAGIC) + _HDR.size + len(js)
        for _kind, p, data_off, nb in plan:
            if nb == 0:
                continue
            with open(p, "rb") as sf:
                sf.seek(data_off)
                left = nb
                while left > 0:
                    chunk = sf.read(min(8 << 20, left))
                    if not chunk:
                        raise TGArchiveError("streaming pack: 源文件提前结束 %r" % (p,))
                    f.write(chunk)
                    obj_crc = zlib.crc32(chunk, obj_crc)
                    left -= len(chunk)
            pos += nb
        entries.append((tg4.SEC_OBJ, 0, obj_off, pos - obj_off, tg4.ALIGN,
                        obj_crc & 0xffffffff))
        pad = (-pos) % tg4.ALIGN
        if pad:
            f.write(b"\x00" * pad)
            pos += pad
        tbl_off = pos
        for e in entries:
            f.write(tg4._SEC.pack(*e))
        pos += len(entries) * tg4._SEC.size
        h = dict(_PLACEHOLDER_CFG)
        h["tok_off"], h["tok_len"] = 0, 0
        h["sect_off"], h["sect_cnt"] = tbl_off, len(entries)
        f.seek(0)
        f.write(tg4._pack_header(h))
    return path


def tg_unpack_checkpoint_stream(path, out_dir):
    """Memory-bounded reader matching `tg_pack_checkpoint_stream`.

    Reads the SEC_OBJ blob via mmap slices and writes one array file at a time
    (peak memory ≈ one array).  Returns a small summary dict.
    """
    import os as _os
    root = os.path.abspath(out_dir)
    r = tg4.TG4(path)
    mv = None
    sec = None
    blob = None
    try:
        if not r.has_section(tg4.SEC_OBJ):
            raise TGArchiveError("不是 streamed checkpoint archive（缺 OBJ 段）")
        r.verify_section(tg4.SEC_OBJ)
        off, ln = r.sections[tg4.SEC_OBJ]
        mv = memoryview(r._m)
        sec = mv[off:off + ln]
        if bytes(sec[:len(_OBJ_MAGIC)]) != _OBJ_MAGIC:
            raise TGArchiveError("bad OBJ payload magic")
        (jlen,) = _HDR.unpack_from(sec, len(_OBJ_MAGIC))
        js = bytes(sec[len(_OBJ_MAGIC) + _HDR.size:
                        len(_OBJ_MAGIC) + _HDR.size + jlen])
        manifest = json.loads(js)
        blob = sec[len(_OBJ_MAGIC) + _HDR.size + jlen:]
        if int(manifest.get("blob_len", -1)) != len(blob):
            raise TGArchiveError("OBJ blob length mismatch")
        fields = {}
        for k_node, v_node in manifest["root"]["items"]:
            fields[_dec_value(k_node, b"", {}, 0, None)] = v_node
        if _dec_value(fields["format"], b"", {}, 0, None) != _CKPT_FORMAT:
            raise TGArchiveError("不是 checkpoint archive")
        os.makedirs(root, exist_ok=True)
        n_arr = 0
        for k_node, v_node in fields["arrays"]["items"]:
            rel = _dec_value(k_node, b"", {}, 0, None)
            p = _safe_out_path(root, rel)
            aoff = int(v_node["off"])
            nb = int(v_node["nbytes"])
            dt = np.dtype(v_node["dtype"])
            shape = tuple(int(s) for s in v_node["shape"])
            if aoff < 0 or aoff + nb > len(blob):
                raise TGArchiveError("OBJ array out of bounds")
            arr = np.frombuffer(blob, dtype=dt, count=nb // dt.itemsize,
                                offset=aoff).reshape(shape).copy()
            os.makedirs(os.path.dirname(p), exist_ok=True)
            np.save(p, arr)
            n_arr += 1
        for k_node, v_node in fields["json"]["items"]:
            rel = _dec_value(k_node, b"", {}, 0, None)
            v = _dec_value(v_node, b"", {}, 0, None)
            p = _safe_out_path(root, rel)
            os.makedirs(os.path.dirname(p), exist_ok=True)
            with open(p, "w", encoding="utf-8") as f:
                json.dump(v, f, ensure_ascii=False)
        n_blob = 0
        for k_node, v_node in fields["blobs"]["items"]:
            rel = _dec_value(k_node, b"", {}, 0, None)
            bs = _dec_value(v_node, b"", {}, 0, None)
            p = _safe_out_path(root, rel)
            os.makedirs(os.path.dirname(p), exist_ok=True)
            with open(p, "wb") as f:
                f.write(bs)
            n_blob += 1
        return {"format": _CKPT_FORMAT, "n_arrays": n_arr,
                "n_json": len(fields["json"]["items"]), "n_blobs": n_blob}
    finally:
        # exported memoryviews hold the mmap -> release before close
        blob = sec = None
        if mv is not None:
            try:
                mv.release()
            except Exception:
                pass
        r.close()
