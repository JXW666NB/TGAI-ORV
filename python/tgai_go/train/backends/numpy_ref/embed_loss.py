# -*- coding: utf-8 -*-
"""嵌入 / 交叉熵 / 索引计划（参考实现）。"""
import numpy as np

from .buffer import NpBuf, arr_of


def _index_src(out_shape, base, divs, strides):
    """按 (base, div, stride) 计划生成源扁平下标：src = base + Σ (coord_d // div_d) * stride_d。"""
    coords = np.indices(tuple(out_shape), dtype=np.int64).reshape(len(out_shape), -1)
    src = np.full(coords.shape[1], int(base), dtype=np.int64)
    for d in range(len(out_shape)):
        src += (coords[d] // int(divs[d])) * int(strides[d])
    return src


class EmbedLossMixin:
    # ---------------- embedding ----------------
    def emb_fwd(self, table, ids, seq, d, vocab, out_shape):
        """查表：out[t] = table[ids[t]]；越界 id 按 cuda 内核规则改写成 unk=0。"""
        seq, d, vocab = int(seq), int(d), int(vocab)
        out_shape = tuple(int(s) for s in out_shape)
        if not (seq and d and vocab):
            return NpBuf(np.zeros(out_shape, np.float32), np.float32)
        ids_i = arr_of(ids).reshape(-1)[:seq].astype(np.int64)
        ids_i = np.where((ids_i < 0) | (ids_i >= vocab), 0, ids_i)
        rows = arr_of(table).reshape(vocab, d)[ids_i]
        return NpBuf(rows.reshape(out_shape).astype(np.float32), np.float32)

    def emb_bwd(self, grad, ids, seq, d, table_shape):
        """散射累加：dw[ids[t]] += grad[t]（重复 id 累加；越界 id 跳过）。"""
        seq, d = int(seq), int(d)
        tshape = tuple(int(s) for s in table_shape)
        dw = np.zeros(tshape, np.float64)
        if seq and d and tshape and tshape[0] > 0:
            ids_i = arr_of(ids).reshape(-1)[:seq].astype(np.int64)
            gv = arr_of(grad).reshape(seq, d).astype(np.float64)
            ok = (ids_i >= 0) & (ids_i < tshape[0])
            np.add.at(dw, ids_i[ok], gv[ok])
        return NpBuf(dw.astype(np.float32), np.float32)

    # ---------------- 交叉熵 ----------------
    def ce_fwd(self, logits, targets, n, v):
        """平均交叉熵：mean_i(logsumexp(logits_i) - logits_i[targets_i])，返回标量缓冲。"""
        n, v = int(n), int(v)
        if n <= 0 or v <= 0:
            return NpBuf(np.array(0.0, np.float64), np.float32)
        L = arr_of(logits).reshape(n, v).astype(np.float64)
        t = arr_of(targets).reshape(-1)[:n].astype(np.int64)
        m = L.max(axis=-1, keepdims=True)
        lse = m[:, 0] + np.log(np.exp(L - m).sum(axis=-1))
        terms = lse - L[np.arange(n), t]
        return NpBuf(np.array(terms.mean(), np.float64), np.float32)

    def ce_bwd(self, logits, targets, n, v, out=None):
        """dlogits = (softmax(logits) - onehot(targets)) / n；out 支持原地写入。"""
        n, v = int(n), int(v)
        if n > 0 and v > 0:
            L = arr_of(logits).reshape(n, v).astype(np.float64)
            t = arr_of(targets).reshape(-1)[:n].astype(np.int64)
            m = L.max(axis=-1, keepdims=True)
            E = np.exp(L - m)
            P = E / E.sum(axis=-1, keepdims=True)
            P[np.arange(n), t] -= 1.0
            d = (P / float(n)).astype(np.float32)
        else:
            d = np.zeros((n, v), np.float32)
        if out is None:
            return NpBuf(d, np.float32)
        if tuple(int(s) for s in out.shape) != (n, v):
            raise ValueError("ce_bwd: out 形状 %s 不是 (%d, %d)" % (out.shape, n, v))
        out.arr[...] = d
        return out

    # ---------------- 索引计划（切片 / repeat_interleave） ----------------
    def index_gather(self, buf, out_shape, base, divs, strides):
        """按 (base, div, stride) 计划收集：out[idx] = in[base + Σ (coord_d // div_d) * stride_d]。"""
        out_shape = tuple(int(s) for s in out_shape)
        if len(divs) != len(out_shape) or len(strides) != len(out_shape):
            raise ValueError("index_gather: 计划长度与输出形状 %s 不符" % (out_shape,))
        if int(np.prod(out_shape)) == 0:
            return NpBuf(np.zeros(out_shape, np.float32), np.float32)
        src = _index_src(out_shape, base, divs, strides)
        return NpBuf(arr_of(buf).reshape(-1)[src].reshape(out_shape), np.float32)

    def index_scatter_add(self, grad, in_shape, base, divs, strides):
        """同一映射的反向：源形状清零后按 atomicAdd 语义累加 grad。"""
        in_shape = tuple(int(s) for s in in_shape)
        ga = arr_of(grad)
        if ga.ndim and (len(divs) != ga.ndim or len(strides) != ga.ndim):
            raise ValueError("index_scatter_add: 计划长度与梯度形状 %s 不符" % (ga.shape,))
        full = np.zeros(in_shape, np.float64).reshape(-1)
        if ga.size:
            src = _index_src(tuple(ga.shape), base, divs, strides)
            np.add.at(full, src, ga.reshape(-1).astype(np.float64))
        return NpBuf(full.reshape(in_shape).astype(np.float32), np.float32)
